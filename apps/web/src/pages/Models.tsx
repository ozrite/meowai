import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError } from "../api";
import type {
  HubModelDetail,
  HubPreset,
  HubSearchItem,
  HubVariant,
  ModelGroupView,
} from "../types";
import { formatBytes, modelLabel, timeAgo, cx } from "../lib";
import { Icon } from "../components/Icons";
import { ConfirmDialog, Empty, FitPill, Modal, ProgressBar, SectionTitle, Skeleton, StatusPill } from "../components/Ui";
import type { AppCtx } from "../App";

/** Fit tiers ordered best-first: prefer a quant that runs fast, then smaller. */
const TIER_RANK: Record<string, number> = { great: 0, good: 0, offload: 1, too_big: 2 };

// Within the same fit tier, prefer a balanced, reliable quant over the
// smallest (ultra-low 2-bit quants of small models produce degraded text).
const QUANT_PREF: [RegExp, number][] = [
  [/(^|[-_])UD-Q4_K_XL/i, 0],
  [/(^|[-_])Q4_K_M/i, 0],
  [/(^|[-_])Q5_K_M/i, 1],
  [/(^|[-_])Q4_K_S/i, 2],
  [/(^|[-_])Q5_K_S/i, 3],
  [/IQ4_XS/i, 3],
  [/(^|[-_])UD-Q4_0/i, 4],
  [/(^|[-_])Q3_K_L/i, 5],
  [/(^|[-_])Q3_K_M/i, 6],
  [/(^|[-_])Q3_K_S/i, 7],
  [/IQ3_XS/i, 8],
  [/IQ2_M/i, 9],
  [/IQ2_XS/i, 10],
  [/(^|[-_])Q2_K/i, 11],
  [/IQ1_M/i, 20],
];

function quantRank(quant?: string | null): number {
  if (!quant) return 15;
  for (const [re, rank] of QUANT_PREF) if (re.test(quant)) return rank;
  return 12;
}

/**
 * Pick the most useful default quant for this machine: anything already in
 * the library wins, otherwise the best-fitting tier with a balanced quant
 * (Q4_K_M preferred), then smaller files.
 */
function pickVariant(variants: HubVariant[], models: ModelGroupView[], recommendedKey?: string | null): string | null {
  if (!variants.length) return null;
  const existing = variants.find((v) => models.some((m) => m.groupId === v.groupId));
  if (existing) return existing.key;
  if (recommendedKey && variants.some((v) => v.key === recommendedKey)) return recommendedKey;
  const ranked = variants
    .map((v, i) => ({ v, i, rank: TIER_RANK[v.fit.tier] ?? 2, q: quantRank(v.quant) }))
    .sort((a, b) => {
      if (a.rank !== b.rank) return a.rank - b.rank;
      // When the model doesn't fit fully, smaller is faster (less SSD streaming);
      // when it fits, prefer a balanced quant.
      if (a.rank >= 1) return a.v.totalBytes - b.v.totalBytes || a.i - b.i;
      return a.q - b.q || a.v.totalBytes - b.v.totalBytes || a.i - b.i;
    });
  return ranked[0]?.v.key ?? variants[0].key;
}

const STREAM_WARNING: Record<string, string> = {
  great: "Fits comfortably. Loads fast and leaves headroom for your other work.",
  good: "Fits with careful context sizing. MeowAI will pick a safe window automatically.",
  offload: "Part of this model will live in system RAM or stream from SSD. Expect slower tokens, never an OOM.",
  too_big: "Larger than your free RAM budget. It can stream from disk, but expect very slow generation.",
};

export function errText(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

function findGroup(models: ModelGroupView[], groupId?: string): ModelGroupView | undefined {
  if (!groupId) return undefined;
  return models.find((m) => m.groupId === groupId);
}

export default function ModelsPage({ ctx }: { ctx: AppCtx }) {
  const [models, setModels] = useState<ModelGroupView[]>([]);
  const [presets, setPresets] = useState<HubPreset[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [uncensoredOnly, setUncensoredOnly] = useState(true);
  const [results, setResults] = useState<HubSearchItem[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [recommendedOnly, setRecommendedOnly] = useState(false);
  const [bestFitFirst, setBestFitFirst] = useState(true);
  const [searchInfo, setSearchInfo] = useState<{ recommendedCount: number; total: number } | null>(null);
  const [detail, setDetail] = useState<HubModelDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState<string | null>(null);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [withDraft, setWithDraft] = useState(true);
  const [withProjector, setWithProjector] = useState(true);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [confirmDelete, setConfirmDelete] = useState<ModelGroupView | null>(null);
  const [speeds, setSpeeds] = useState<Record<string, number>>({});
  const samplesRef = useRef<Record<string, { bytes: number; at: number }>>({});
  const speedsRef = useRef<Record<string, number>>({});
  const modelsRef = useRef<ModelGroupView[]>([]);
  const visibleResults = useMemo(
    () => (results ?? []).filter((r) => !recommendedOnly || r.recommended),
    [results, recommendedOnly],
  );
  const hw = ctx.overview?.hardware;
  const deviceWord = hw?.os === "macos" ? "Mac" : "PC";
  const machineTitle = hw
    ? `${hw.cpuName} · ${formatBytes(hw.totalRamBytes)} ${hw.unifiedMemory ? "unified memory" : "RAM"}`
    : "this machine";

  const refresh = useCallback(async () => {
    try {
      const res = await api.models();
      modelsRef.current = res.models;
      setModels(res.models);
      // Estimate live download speed from consecutive poll samples.
      const now = performance.now();
      const next: Record<string, number> = {};
      for (const m of res.models) {
        const prev = samplesRef.current[m.groupId];
        if (m.active && prev && now > prev.at && m.downloadedBytes >= prev.bytes) {
          const instant = ((m.downloadedBytes - prev.bytes) / (now - prev.at)) * 1000;
          // Smooth with the previous estimate so small poll jitter doesn't flicker.
          next[m.groupId] = speedsRef.current[m.groupId] ? speedsRef.current[m.groupId] * 0.45 + instant * 0.55 : instant;
        }
        samplesRef.current[m.groupId] = { bytes: m.downloadedBytes, at: now };
      }
      speedsRef.current = next;
      setSpeeds(next);
    } catch (e) {
      // Keep the last good view; transient daemon start-up errors are common.
      console.warn("models refresh failed", e);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    api.presets().then(setPresets).catch((e) => ctx.toast(errText(e), "bad"));
    refresh();
    const t = window.setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, 2500);
    return () => window.clearInterval(t);
  }, [refresh]);

  const run = async (label: string, fn: () => Promise<unknown>, okMsg?: string) => {
    setBusy(label);
    try {
      await fn();
      if (okMsg) ctx.toast(okMsg, "ok");
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(null);
      await refresh();
      await ctx.refresh();
    }
  };

  const search = async (q = query) => {
    const term = q.trim();
    if (!term) {
      ctx.toast("Type a model name, author, or keyword to search Hugging Face.", "info");
      return;
    }
    setSearching(true);
    try {
      const res = await api.hubSearch(term, 24, uncensoredOnly, bestFitFirst);
      setResults(res.items);
      setSearchInfo({ recommendedCount: res.recommendedCount, total: res.items.length });
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setSearching(false);
    }
  };

  const openRepo = async (repoId: string, force = false) => {
    setDetailLoading(repoId);
    try {
      const d = await api.hubModel(repoId, force);
      setDetail(d);
      setWithDraft(true);
      setWithProjector(true);
      setSelectedKey(pickVariant(d.variants, modelsRef.current, d.recommendedVariantKey));
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setDetailLoading(null);
    }
  };

  const addDraft = async (m: ModelGroupView) => {
    if (!m.repoId) {
      ctx.toast("This model has no Hugging Face repo to fetch a draft head from.", "info");
      return;
    }
    setBusy(`draftadd-${m.groupId}`);
    try {
      const d = await api.hubModel(m.repoId);
      const head = d.draftHeads?.[0];
      if (!head) {
        ctx.toast(`No draft head is published for ${m.repoId.split("/")[1] ?? "this model"} — it already runs at full speed.`, "info");
        return;
      }
      await api.getDraft(m.groupId, head.filename);
      ctx.toast(`Fetching ${head.label} (${formatBytes(head.size)}). Faster decoding starts after the next load.`, "ok");
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(null);
      await refresh();
      void ctx.refresh();
    }
  };

  const addProjector = async (m: ModelGroupView) => {
    if (!m.repoId) {
      ctx.toast("This model has no Hugging Face repo to fetch a vision projector from.", "info");
      return;
    }
    setBusy(`projadd-${m.groupId}`);
    try {
      const d = await api.hubModel(m.repoId);
      const proj = d.projectors?.[0];
      if (!proj) {
        ctx.toast("No multimodal projector (mmproj) is published for this repo — it is text-only.", "info");
        return;
      }
      await api.getProjector(m.groupId, proj.filename);
      ctx.toast(`Fetching ${proj.label} (${formatBytes(proj.size)}). Image input works after the next load.`, "ok");
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(null);
      await refresh();
      void ctx.refresh();
    }
  };

  const orderedVariants: HubVariant[] = useMemo(() => {
    if (!detail) return [];
    const selected = detail.variants.find((v) => v.key === selectedKey);
    if (!selected) return detail.variants;
    return [selected, ...detail.variants.filter((v) => v.key !== selected.key)];
  }, [detail, selectedKey]);

  const selectedVariant: HubVariant | undefined = useMemo(
    () => detail?.variants.find((v) => v.key === selectedKey) ?? detail?.variants[0],
    [detail, selectedKey],
  );

  const totalModelBytes = models.reduce((n, m) => n + m.totalBytes, 0);
  const readyCount = models.filter((m) => m.ready).length;

  return (
    <>
      <div className="page-head">
        <div>
          <h2>Model Hub</h2>
          <p className="muted">
            Search Hugging Face GGUF repos, see how each quant fits <em>this</em> machine, download with resume, then run it
            locally. Everything lives inside your MeowAI home.
          </p>
        </div>
        <div className="actions">
          <button className="btn ghost sm" onClick={() => refresh()} title="Refresh local models">
            Refresh
          </button>
        </div>
      </div>

      {/* Local library */}
      <section className="section">
        <SectionTitle
          title="Your library"
          sub={
            models.length
              ? `${models.length} group${models.length === 1 ? "" : "s"} · ${readyCount} ready · ${formatBytes(totalModelBytes)}`
              : "No models yet"
          }
        />

        {loading && models.length === 0 ? (
          <div className="grid cards">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} h={170} />
            ))}
          </div>
        ) : models.length === 0 ? (
          <Empty
            title="Your library is empty"
            hint="Pick a curated uncensored preset below, or search Hugging Face for any GGUF repository. A small 0.8B model is a great first test."
          />
        ) : (
          <div className="grid cards">
            {models.map((m) => {
              const active = m.active;
              const filesOpen = !!expanded[m.groupId];
              const isBusy = busy !== null;
              return (
                <article key={m.groupId} className={cx("model-card", m.loaded && "loaded")}>
                  <div className="row between" style={{ alignItems: "flex-start", gap: 10 }}>
                    <div className="grow" style={{ minWidth: 0 }}>
                      <h3 className="ellipsis" title={m.repoId ?? undefined}>
                        {modelLabel(m)}
                      </h3>
                      <div className="small muted ellipsis" title={`${m.repoId ?? "local"} · ${m.variant ?? m.primaryFile ?? ""}`}>
                        {m.repoId ?? m.primaryFile ?? "Local file"}
                      </div>
                    </div>
                    <div className="row" style={{ gap: 6, flexWrap: "wrap", justifyContent: "flex-end" }}>
                      {m.loaded ? (
                        <StatusPill kind="ok">{ctx.overview?.loaded?.streaming ? "Live · Stream" : "Live"}</StatusPill>
                      ) : m.ready ? (
                        <StatusPill kind="accent">Ready</StatusPill>
                      ) : m.status === "failed" ? (
                        <StatusPill kind="bad">Failed</StatusPill>
                      ) : m.status === "missing" ? (
                        <StatusPill kind="bad">Missing files</StatusPill>
                      ) : m.status === "pending" ? (
                        <StatusPill kind="warn">Not downloaded</StatusPill>
                      ) : (
                        <StatusPill kind="warn">{m.status}</StatusPill>
                      )}
                    </div>
                  </div>

                  <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 10 }}>
                    {m.quant ? <span className="pill">{m.quant}</span> : null}
                    <FitPill fit={m.fit} />
                    {m.fit.isMoe ? <span className="pill">MoE</span> : null}
                    <span className="pill">{formatBytes(m.totalBytes)}</span>
                  </div>

                  {active ? (
                    <div style={{ marginTop: 12 }}>
                      <div className="row between small">
                        <span className="muted">
                          {m.status === "verifying"
                            ? "Verifying checksum…"
                            : speeds[m.groupId]
                              ? `Downloading · ${formatBytes(speeds[m.groupId])}/s`
                              : "Downloading…"}
                        </span>
                        <span className="mono">
                          {formatBytes(m.downloadedBytes)} / {formatBytes(m.totalBytes)}
                        </span>
                      </div>
                      <div style={{ margin: "7px 0 10px" }}>
                        <ProgressBar value={m.progress * 100} label={`${m.name} download progress`} />
                      </div>
                      {m.status === "downloading" || m.status === "verifying" ? (
                        <button
                          className="btn danger sm"
                          disabled={isBusy}
                          onClick={() => run(`cancel-${m.groupId}`, () => api.cancelDownload(m.groupId), "Download paused. Resume any time — partial data is kept.")}
                        >
                          Pause download
                        </button>
                      ) : (
                        <button
                          className="btn primary sm"
                          disabled={isBusy}
                          onClick={() => run(`resume-${m.groupId}`, () => api.resumeModel(m.groupId), "Resuming from where it stopped.")}
                        >
                          Resume download
                        </button>
                      )}
                    </div>
                  ) : (
                    <div style={{ marginTop: 10 }}>
                      {!m.ready ? (
                        <>
                          <div style={{ marginBottom: 7 }}>
                            <ProgressBar value={m.progress * 100} label={`${m.name} download progress`} size="sm" />
                          </div>
                          <div className="small" style={{ color: "var(--warn)", marginBottom: 4 }}>
                            Download incomplete · {formatBytes(m.downloadedBytes)} of {formatBytes(m.totalBytes)} kept on disk
                          </div>
                        </>
                      ) : null}
                      <p className="small muted" style={{ margin: 0 }}>
                        {STREAM_WARNING[m.fit.tier]}
                      </p>
                    </div>
                  )}

                  {m.fit.tier !== "great" && m.ready ? (
                    <p className="tiny muted" style={{ margin: "6px 0 0" }} title={m.fit.detail}>
                      Fit plan: {m.fit.headline} · baseline context {m.fit.recommendedContext.toLocaleString()} tokens{m.fit.isMoe && m.fit.tier === "offload" ? " · Stream Engine auto-enlarges (32,768 on 16 GB)" : ""}
                    </p>
                  ) : null}

                  <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 14 }}>
                    {m.loaded ? (
                      <button className="btn sm" disabled={isBusy} onClick={() => run("unload", async () => {
                        const r = await api.unload();
                        ctx.refresh();
                        return r;
                      }, "Model unloaded. Memory returned.")}>
                        Unload
                      </button>
                    ) : m.ready ? (
                      <button
                        className="btn primary sm"
                        disabled={isBusy}
                        onClick={() => {
                          ctx.toast("Loading into memory — this can take a moment…", "info");
                          run(`load-${m.groupId}`, () => api.load(m.groupId), `${m.name} is ready to chat.`);
                        }}
                      >
                        {busy === `load-${m.groupId}` ? "Loading…" : "Load model"}
                      </button>
                    ) : null}
                    {!m.ready && !m.active ? (
                      <button
                        className="btn primary sm"
                        disabled={isBusy}
                        onClick={() => run(`resume-${m.groupId}`, () => api.resumeModel(m.groupId), "Resuming from where it stopped.")}
                      >
                        Resume download
                      </button>
                    ) : null}
                    {m.ready ? (
                      <button className="btn ghost sm" onClick={() => ctx.openModel(m.groupId)}>
                        Open in chat
                      </button>
                    ) : null}
                    <button
                      className="btn ghost sm"
                      onClick={() => setExpanded((e) => ({ ...e, [m.groupId]: !e[m.groupId] }))}
                    >
                      {filesOpen ? "Hide files" : `Files (${m.files.length + (m.draft ? 1 : 0) + (m.projector ? 1 : 0)})`}
                    </button>
                    <button
                      className="btn ghost sm danger"
                      disabled={isBusy || m.loaded}
                      title={m.loaded ? "Unload the model before deleting it" : "Delete this model from the MeowAI home"}
                      onClick={() => setConfirmDelete(m)}
                    >
                      Delete
                    </button>
                  </div>

                  {m.ready ? (
                    m.draft ? (
                      m.draft.status === "ready" ? (
                        <div className="draft-row">
                          <span className="pill ok">
                            <Icon name="spark" size={11} /> {m.draft.label || "Draft head"} ready
                          </span>
                          <span className="tiny muted">Draft-head decoding is used automatically on the next load.</span>
                          <button
                            className="btn ghost sm"
                            disabled={isBusy || m.loaded}
                            title={m.loaded ? "Unload the model before removing its draft head" : "Remove the draft head from disk"}
                            onClick={() => run(`draftrm-${m.groupId}`, () => api.removeDraft(m.groupId), "Draft head removed.")}
                          >
                            Remove boost
                          </button>
                        </div>
                      ) : (
                        <div className="draft-row">
                          <span className="pill warn">
                            <Icon name="spark" size={11} /> Draft head{" "}
                            {m.draft.status === "downloading" || m.draft.status === "verifying"
                              ? `${Math.round(m.draft.progress * 100)}%`
                              : m.draft.status}
                          </span>
                          <span className="tiny muted">
                            {formatBytes(m.draft.downloadedBytes)} / {formatBytes(m.draft.size)}
                          </span>
                          {m.draft.status !== "downloading" && m.draft.status !== "verifying" ? (
                            <button
                              className="btn ghost sm"
                              disabled={isBusy}
                              onClick={() => run(`draftdl-${m.groupId}`, () => api.getDraft(m.groupId, m.draft!.filename), "Resuming draft head download.")}
                            >
                              Resume boost
                            </button>
                          ) : null}
                        </div>
                      )
                    ) : m.repoId && m.fit.isMoe && (m.fit.tier === "offload" || m.fit.tier === "too_big") ? (
                      <div className="draft-row">
                        <button
                          className="btn ghost sm"
                          disabled={isBusy}
                          title="Fetch this model's published draft head for faster decoding"
                          onClick={() => void addDraft(m)}
                        >
                          <Icon name="spark" size={13} /> {busy === `draftadd-${m.groupId}` ? "Checking…" : "Add speed boost"}
                        </button>
                        <span className="tiny muted">Optional draft head — about +25% faster decoding with the Stream Engine.</span>
                      </div>
                    ) : null
                  ) : null}

                  {m.ready ? (
                    m.projector ? (
                      <div className="draft-row vision-row">
                        {m.projector.status === "ready" ? (
                          <>
                            <span className="pill ok">
                              <Icon name="globe" size={11} /> {m.projector.label || "Vision projector"} ready
                            </span>
                            <span className="tiny muted">Images and video frames work on the next chat turn.</span>
                            <button
                              className="btn ghost sm"
                              disabled={isBusy || m.loaded}
                              title={m.loaded ? "Unload the model before removing its vision projector" : "Remove the vision projector from disk"}
                              onClick={() => run(`projrm-${m.groupId}`, () => api.removeProjector(m.groupId), "Vision projector removed.")}
                            >
                              Remove vision
                            </button>
                          </>
                        ) : (
                          <>
                            <span className="pill warn">
                              <Icon name="globe" size={11} /> Vision projector{" "}
                              {m.projector.status === "downloading" || m.projector.status === "verifying"
                                ? `${Math.round(m.projector.progress * 100)}%`
                                : m.projector.status}
                            </span>
                            <span className="tiny muted">
                              {formatBytes(m.projector.downloadedBytes)} / {formatBytes(m.projector.size)}
                            </span>
                            {m.projector.status !== "downloading" && m.projector.status !== "verifying" ? (
                              <button
                                className="btn ghost sm"
                                disabled={isBusy}
                                onClick={() => run(`projdl-${m.groupId}`, () => api.getProjector(m.groupId, m.projector!.filename), "Resuming vision projector download.")}
                              >
                                Resume vision
                              </button>
                            ) : null}
                          </>
                        )}
                      </div>
                    ) : m.repoId ? (
                      <div className="draft-row vision-row">
                        <button
                          className="btn ghost sm"
                          disabled={isBusy}
                          title="Fetch this repo's multimodal projector (mmproj) so the model can read images and video frames"
                          onClick={() => void addProjector(m)}
                        >
                          <Icon name="globe" size={13} /> {busy === `projadd-${m.groupId}` ? "Checking…" : "Add vision"}
                        </button>
                        <span className="tiny muted">Optional vision projector (mmproj) — lets you attach images and video frames.</span>
                      </div>
                    ) : null
                  ) : null}

                  {filesOpen ? (
                    <div className="model-files">
                      {m.files.map((f) => (
                        <div className="f" key={f.id}>
                          <div className="row between" style={{ gap: 8 }}>
                            <span className="ellipsis mono small" title={f.filename}>
                              {f.filename}
                            </span>
                            <span className={cx("dot-status", f.status)} title={f.status} />
                          </div>
                          <div className="tiny muted">
                            {formatBytes(f.downloadedBytes)} / {formatBytes(f.size)} · {f.status}
                            {f.error ? ` · ${f.error}` : ""}
                          </div>
                        </div>
                      ))}
                      {m.draft ? (
                        <div className="f" key={m.draft.id}>
                          <div className="row between" style={{ gap: 8 }}>
                            <span className="ellipsis mono small" title={m.draft.filename}>
                              {m.draft.filename} · draft head
                            </span>
                            <span className={cx("dot-status", m.draft.status)} title={m.draft.status} />
                          </div>
                          <div className="tiny muted">
                            {formatBytes(m.draft.downloadedBytes)} / {formatBytes(m.draft.size)} · {m.draft.status}
                            {m.draft.error ? ` · ${m.draft.error}` : ""}
                          </div>
                        </div>
                      ) : null}
                      {m.projector ? (
                        <div className="f" key={m.projector.id}>
                          <div className="row between" style={{ gap: 8 }}>
                            <span className="ellipsis mono small" title={m.projector.filename}>
                              {m.projector.filename} · vision projector
                            </span>
                            <span className={cx("dot-status", m.projector.status)} title={m.projector.status} />
                          </div>
                          <div className="tiny muted">
                            {formatBytes(m.projector.downloadedBytes)} / {formatBytes(m.projector.size)} · {m.projector.status}
                            {m.projector.error ? ` · ${m.projector.error}` : ""}
                          </div>
                        </div>
                      ) : null}
                      <div className="tiny muted" style={{ marginTop: 8 }}>
                        Group <span className="mono">{m.groupId}</span> · context {m.loadedContext ? m.loadedContext.toLocaleString() : m.fit.recommendedContext.toLocaleString()} tokens
                      </div>
                    </div>
                  ) : null}
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Curated presets */}
      <section className="section">
        <SectionTitle
          title="Curated starting points"
          sub="Uncensored and high-value GGUF releases that work well on local machines. Pick a quant inside each repo after MeowAI checks fit."
        />
        <div className="grid cards">
          {presets.map((p) => (
            <article key={p.id} className="preset-card">
              <div className="row between" style={{ alignItems: "flex-start", gap: 8 }}>
                <h3>{p.title}</h3>
                {p.featured ? <span className="pill accent">Featured</span> : null}
              </div>
              <p>{p.blurb}</p>
              <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 4 }}>
                {p.tags.map((t) => (
                  <span className="pill" key={t}>
                    {t}
                  </span>
                ))}
              </div>
              <div className="row between" style={{ marginTop: 14, gap: 8 }}>
                <span className="tiny muted mono ellipsis" title={p.repoId}>
                  {p.repoId}
                </span>
                <button
                  className="btn primary sm"
                  disabled={detailLoading === p.repoId}
                  onClick={() => openRepo(p.repoId)}
                >
                  {detailLoading === p.repoId ? "Reading…" : "Choose a quant"}
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Hugging Face search */}
      <section className="section">
        <SectionTitle
          title="Hugging Face GGUF search"
          sub="Search the public Hub for GGUF repos. Split-shard models are grouped automatically; mmproj files are hidden from the main list."
        />
        <form
          className="filters"
          onSubmit={(e) => {
            e.preventDefault();
            search();
          }}
        >
          <div className="search-box grow">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden>
              <circle cx="11" cy="11" r="7" />
              <path d="m20 20-3.5-3.5" />
            </svg>
            <input
              className="input"
              placeholder="e.g. Qwen4 uncensored GGUF, abliterated, DeepSeek, Kimi K3…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search Hugging Face GGUF models"
            />
          </div>
          <button className="btn primary" type="submit" disabled={searching}>
            {searching ? "Searching…" : "Search Hub"}
          </button>
          <label className="check-row" style={{ cursor: "pointer", whiteSpace: "nowrap" }} title="Show uncensored / abliterated repos first">
            <span className={cx("check-icon", uncensoredOnly ? "ok" : "")}>{uncensoredOnly ? "✓" : ""}</span>
            <span className="small">Uncensored first</span>
            <input
              type="checkbox"
              checked={uncensoredOnly}
              onChange={(e) => setUncensoredOnly(e.target.checked)}
              style={{ display: "none" }}
            />
          </label>
          <label className="check-row" style={{ cursor: "pointer", whiteSpace: "nowrap" }} title="Rank repos by how well they fit this computer's memory and GPU">
            <span className={cx("check-icon", bestFitFirst ? "ok" : "")}>{bestFitFirst ? "✓" : ""}</span>
            <span className="small">Best fit for this {deviceWord} first</span>
            <input
              type="checkbox"
              checked={bestFitFirst}
              onChange={(e) => setBestFitFirst(e.target.checked)}
              style={{ display: "none" }}
            />
          </label>
          <label className="check-row" style={{ cursor: "pointer", whiteSpace: "nowrap" }} title="Only show repos with a quant that runs well on this machine">
            <span className={cx("check-icon", recommendedOnly ? "ok" : "")}>{recommendedOnly ? "✓" : ""}</span>
            <span className="small">Recommended only</span>
            <input
              type="checkbox"
              checked={recommendedOnly}
              onChange={(e) => setRecommendedOnly(e.target.checked)}
              style={{ display: "none" }}
            />
          </label>
        </form>

        {results !== null ? (
          <>
            <div className="search-banner">
              <span className="search-banner-ico" aria-hidden>
                <Icon name="spark" size={15} />
              </span>
              <div className="grow">
                <b>
                  {searchInfo ? `${searchInfo.recommendedCount} of ${searchInfo.total}` : results.length} repos have a quant
                  recommended for this {deviceWord}
                </b>
                <span className="small muted">
                  {" "}
                  — checked against <b>{machineTitle}</b>. Brightened cards fit fully; cards marked{" "}
                  <span className="pill accent" style={{ padding: "1px 7px", fontSize: 10.5 }}>★ Recommended</span> fit in
                  memory or run through the MeowAI Stream Engine. Dimmed cards would spill or stream slowly.
                </span>
              </div>
            </div>
            {visibleResults.length === 0 ? (
              <Empty
                title={results.length === 0 ? "Nothing matched" : "No recommended matches in this list"}
                hint={
                  results.length === 0
                    ? uncensoredOnly
                      ? "Try turning off “Uncensored first”, or search a broader term like “Qwen3” or “GGUF”."
                      : "Try a broader term, or open a repo by its full id like unsloth/Qwen3.5-4B-GGUF."
                    : "Turn off “Recommended only” to see every repo with its fit badge, or try a smaller quant / different model family."
                }
              />
            ) : (
              <div className="grid cards" style={{ marginTop: 12 }}>
                {visibleResults.map((r) => {
                  const best = r.bestVariantBytes ? formatBytes(r.bestVariantBytes) : null;
                  return (
                    <article
                      key={r.id}
                      className={cx("repo-card", r.recommended ? "recommended" : "dim")}
                    >
                      <div className="row between" style={{ alignItems: "flex-start", gap: 8 }}>
                        <h4 className="ellipsis" title={r.id}>
                          {r.id}
                        </h4>
                        <div className="row" style={{ gap: 5, flexShrink: 0, flexWrap: "wrap", justifyContent: "flex-end" }}>
                          {r.recommended ? <span className="pill accent">★ Recommended</span> : null}
                          {r.uncensored ? <span className="pill ok">uncensored</span> : null}
                          {r.gated ? <span className="pill warn">gated</span> : null}
                        </div>
                      </div>
                      {r.fit ? (
                        <div className="repo-fit">
                          <FitPill fit={r.fit} />
                          {r.bestVariantLabel ? (
                            <span className="small muted ellipsis" title={r.bestVariantLabel}>
                              best quant: <b>{r.bestVariantLabel}</b>
                              {best ? ` · ${best}` : ""}
                            </span>
                          ) : null}
                          {r.paramsB ? <span className="pill">{r.paramsB}B</span> : null}
                          {r.isMoe ? <span className="pill">MoE</span> : null}
                        </div>
                      ) : null}
                      {r.recommendation ? <div className="repo-rec">{r.recommendation}</div> : null}
                      <div className="meta">
                        ↓ {r.downloads.toLocaleString()} downloads · ♥ {r.likes.toLocaleString()} · updated{" "}
                        {timeAgo(r.lastModified ? Date.parse(r.lastModified) / 1000 : null)}
                        {r.variantCount ? ` · ${r.variantCount} quant${r.variantCount === 1 ? "" : "s"}` : ""}
                        {r.approxRepoBytes ? ` · ~${formatBytes(r.approxRepoBytes)}` : ""}
                      </div>
                      <div className="row" style={{ gap: 5, flexWrap: "wrap", margin: "8px 0 12px" }}>
                        {r.pipelineTag ? <span className="pill">{r.pipelineTag}</span> : null}
                        {(r.tags || [])
                          .filter((t) => !t.includes(":"))
                          .slice(0, 4)
                          .map((t) => (
                            <span className="pill" key={t}>
                              {t}
                            </span>
                          ))}
                      </div>
                      <button
                        className={cx("btn sm", r.recommended ? "primary" : "ghost")}
                        disabled={detailLoading === r.id}
                        onClick={() => openRepo(r.id)}
                      >
                        {detailLoading === r.id ? "Reading files…" : r.recommended ? "View recommended quant" : "View quants"}
                      </button>
                    </article>
                  );
                })}
              </div>
            )}
          </>
        ) : (
          <p className="small muted" style={{ marginTop: 10 }}>
            Tip: MeowAI checks every result against <b>this computer’s</b> memory, GPU and disk while you search, then brightens
            the repos that fit and puts the best match first. Every repo opens as a list of quants with its fit estimate before
            anything is downloaded.
          </p>
        )}
      </section>

      {/* Repo / quant picker */}
      {detail ? (
        <Modal
          title={detail.repoId}
          onClose={() => setDetail(null)}
          wide
          footer={
            <>
              <button className="btn ghost" onClick={() => setDetail(null)}>
                Close
              </button>
              {selectedVariant ? (
                <ActionForVariant
                  detail={detail}
                  variant={selectedVariant}
                  existing={findGroup(models, selectedVariant.groupId)}
                  busy={busy}
                  onDownload={() => {
                    run(`hubdl-${selectedVariant.groupId}`, () => api.download(detail.repoId, selectedVariant.key, withDraft && (detail.draftHeads?.length ?? 0) > 0, withProjector && (detail.projectors?.length ?? 0) > 0), "Download started. You can close this window — progress stays visible in the library.");
                    setDetail(null);
                  }}
                  onResume={(groupId) => run(`resume-${groupId}`, () => api.resumeModel(groupId), "Resuming download.")}
                  onCancel={(groupId) => run(`cancel-${groupId}`, () => api.cancelDownload(groupId), "Download paused.")}
                  onLoad={(groupId) => {
                    setDetail(null);
                    ctx.toast("Loading into memory — this can take a moment…", "info");
                    run(`load-${groupId}`, () => api.load(groupId), "Model loaded.");
                  }}
                />
              ) : null}
            </>
          }
        >
          <div className="small muted" style={{ marginBottom: 12 }}>
            {detail.author ? `by ${detail.author} · ` : ""}↓ {detail.downloads.toLocaleString()} · ♥ {detail.likes.toLocaleString()}
            {detail.license ? ` · ${detail.license}` : ""}
            {detail.uncensored ? " · uncensored-friendly" : ""}
            {detail.gated ? " · gated (needs HF_TOKEN on the daemon)" : ""}
            <div style={{ marginTop: 4 }}>
              Total repo size: {formatBytes(detail.totalRepoBytes)}. MeowAI only downloads the shard group you select, verifies SHA-256
              where the Hub provides it, and stores it inside your MeowAI home.
            </div>
          </div>
          {detail.variants.length === 0 ? (
            <Empty title="No GGUF files found" hint="This repo may not contain GGUF models, or its files are still processing on the Hub. Try another repo." />
          ) : (
            <div style={{ display: "grid", gap: 8 }}>
              {orderedVariants.map((v) => {
                const g = findGroup(models, v.groupId);
                const active = v.key === selectedVariant?.key;
                return (
                  <button
                    type="button"
                    key={v.key}
                    className={cx("variant", active && "selected")}
                    onClick={() => setSelectedKey(v.key)}
                    style={{ textAlign: "left", font: "inherit", color: "inherit", cursor: "pointer" }}
                  >
                    <div className="variant-head">
                      <div className="row" style={{ gap: 7, flexWrap: "wrap" }}>
                        <strong>{v.label}</strong>
                        {detail.recommendedVariantKey === v.key ? <span className="pill accent">★ Recommended</span> : null}
                        {v.quant ? <span className="pill">{v.quant}</span> : null}
                        <span className="pill">{formatBytes(v.totalBytes)}</span>
                        {v.files.length > 1 ? <span className="pill">{v.files.length} shards</span> : null}
                        {g?.ready ? <StatusPill kind="accent">In library</StatusPill> : g?.active ? <StatusPill kind="warn">Downloaded partially</StatusPill> : null}
                      </div>
                      <FitPill fit={v.fit} />
                    </div>
                    <div className="fit-row">
                      <span>{v.fit.headline}</span>
                      <span className="muted tiny" style={{ textAlign: "right" }}>
                        {v.fit.detail}
                      </span>
                    </div>
                    {g && !g.ready && g.totalBytes > 0 ? (
                      <div style={{ marginTop: 7 }}>
                        <ProgressBar value={g.progress * 100} label={`${v.label} download progress`} size="sm" />
                      </div>
                    ) : null}
                  </button>
                );
              })}
            </div>
          )}
          {detail.draftHeads && detail.draftHeads.length > 0 ? (
            <label className="draft-opt">
              <input type="checkbox" checked={withDraft} onChange={(e) => setWithDraft(e.target.checked)} />
              <span>
                <b>Add {detail.draftHeads[0].label}</b> ({formatBytes(detail.draftHeads[0].size)}) — speculative decoding for about
                +25% faster replies on the Stream Engine. Downloaded with the model; optional.
              </span>
            </label>
          ) : null}
          {detail.projectors && detail.projectors.length > 0 ? (
            <label className="draft-opt">
              <input type="checkbox" checked={withProjector} onChange={(e) => setWithProjector(e.target.checked)} />
              <span>
                <b>Add {detail.projectors[0].label}</b> ({formatBytes(detail.projectors[0].size)}) — multimodal projector so this
                model can read images and video frames. Downloaded with the model; optional.
              </span>
            </label>
          ) : null}
          {selectedVariant ? (
            <div className="small muted" style={{ marginTop: 12 }}>
              Estimated fit uses free memory right now, a safe reserve, and KV-cache needs for context. These are estimates — the
              runtime reports the real context after load.
            </div>
          ) : null}
        </Modal>
      ) : null}

      {detailLoading && !detail ? (
        <div className="toast-wrap">
          <div className="toast info">Reading repository file list from Hugging Face…</div>
        </div>
      ) : null}

      {confirmDelete ? (
        <ConfirmDialog
          title={`Delete ${confirmDelete.name}?`}
          body={
            <>
              This removes the local model files from <span className="mono">{ctx.overview?.home ?? "your MeowAI home"}</span> and
              marks the ledger entry deleted. You can download it again from the Hub at any time.
            </>
          }
          confirmLabel="Delete model"
          danger
          busy={busy !== null}
          onCancel={() => setConfirmDelete(null)}
          onConfirm={() => {
            const g = confirmDelete;
            setConfirmDelete(null);
            void run(`del-${g.groupId}`, () => api.deleteModel(g.groupId), "Model deleted and ledger reconciled.");
          }}
        />
      ) : null}
    </>
  );
}

function ActionForVariant({
  detail,
  variant,
  existing,
  busy,
  onDownload,
  onResume,
  onCancel,
  onLoad,
}: {
  detail: HubModelDetail;
  variant: HubVariant;
  existing?: ModelGroupView;
  busy: string | null;
  onDownload: () => void;
  onResume: (groupId: string) => void;
  onCancel: (groupId: string) => void;
  onLoad: (groupId: string) => void;
}) {
  const disabled = busy !== null;
  if (existing?.ready) {
    return (
      <>
        {existing.loaded ? (
          <span className="pill ok">Currently loaded</span>
        ) : (
          <button className="btn primary" disabled={disabled} onClick={() => onLoad(existing.groupId)}>
            Load {detail.repoId.split("/")[1] ?? "model"}
          </button>
        )}
      </>
    );
  }
  if (existing && !existing.ready && existing.totalBytes > 0) {
    const downloading = existing.status === "downloading" || existing.status === "verifying";
    return (
      <>
        <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 210, flex: 1 }}>
          <ProgressBar value={existing.progress * 100} label="Download progress" size="sm" />
          <span className="small muted mono" style={{ whiteSpace: "nowrap" }}>
            {formatBytes(existing.downloadedBytes)} / {formatBytes(existing.totalBytes)}
          </span>
        </div>
        {downloading ? (
          <button className="btn danger" disabled={disabled} onClick={() => onCancel(existing.groupId)}>
            Pause download
          </button>
        ) : (
          <button className="btn primary" disabled={disabled} onClick={() => onResume(existing.groupId)}>
            Resume download
          </button>
        )}
      </>
    );
  }
  return (
    <button className="btn primary" disabled={disabled} onClick={onDownload}>
      Download {formatBytes(variant.totalBytes)} ({variant.files.length} file{variant.files.length === 1 ? "" : "s"})
    </button>
  );
}
