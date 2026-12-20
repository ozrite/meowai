import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { DoctorReport, Inventory } from "../types";
import { cx, formatBytes, formatDate, timeAgo } from "../lib";
import { Empty, SectionTitle, Skeleton, Stat, StatusPill } from "../components/Ui";
import { Icon } from "../components/Icons";
import type { AppCtx } from "../App";
import { errText } from "./Models";

export default function ActivityPage({ ctx }: { ctx: AppCtx }) {
  const [doctor, setDoctor] = useState<DoctorReport | null>(null);
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [lastRepair, setLastRepair] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const { toast } = ctx;

  const refresh = useCallback(
    async (opts: { manual?: boolean } = {}) => {
      try {
        const [d, inv] = await Promise.all([api.doctor(), api.inventory()]);
        setDoctor(d);
        setInventory(inv);
        setPollError(null);
      } catch (e) {
        // Polling failures stay quiet in the page (inline notice + Retry)
        // instead of firing a toast every few seconds.
        setPollError(errText(e));
        if (opts.manual) toast(errText(e), "bad");
      } finally {
        setLoading(false);
      }
    },
    [toast],
  );

  useEffect(() => {
    void refresh();
    const t = window.setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, 5000);
    return () => window.clearInterval(t);
  }, [refresh]);

  const repair = async () => {
    setBusy(true);
    try {
      const res = await api.repair();
      setLastRepair(
        `Reconciled ledger · removed ${res.removedOrphanPartials} orphan partial file${res.removedOrphanPartials === 1 ? "" : "s"} · resumed ${res.resume.length} download${res.resume.length === 1 ? "" : "s"}`,
      );
      toast("Repair complete. Storage is reconciled.", "ok");
      await refresh();
      await ctx.refresh();
    } catch (e) {
      toast(errText(e), "bad");
    } finally {
      setBusy(false);
    }
  };

  const stats = doctor?.stats ?? inventory?.stats;
  const artifacts = inventory?.artifacts ?? [];
  const orphanPartials = doctor?.orphanPartials ?? inventory?.orphanPartials ?? [];
  const incompleteGroups = doctor?.incompleteGroups ?? inventory?.incompleteGroups ?? [];
  // Non-ready model files that are sitting on disk with a partial download.
  const partialDownloads = artifacts.filter(
    (a) => a.kind === "model" && (a.status === "failed" || a.status === "interrupted" || a.status === "missing") && a.downloadedBytes > 0,
  );
  const [resuming, setResuming] = useState<string | null>(null);
  const resumeDownload = async (groupId: string, label: string) => {
    setResuming(groupId);
    try {
      await api.resumeModel(groupId);
      toast(`Resuming ${label}. Progress stays in the background.`, "ok");
      await refresh();
      await ctx.refresh();
    } catch (e) {
      toast(errText(e), "bad");
    } finally {
      setResuming(null);
    }
  };

  return (
    <>
      <div className="page-head">
        <div>
          <h2>Storage &amp; Health</h2>
          <p className="muted">
            Every byte MeowAI manages lives under one root folder and is tracked in a ledger. Check health, find orphaned
            partial downloads or incomplete shard groups, and repair with one click.
          </p>
        </div>
        <div className="actions">
          <button className="btn ghost sm" onClick={() => void refresh({ manual: true })} disabled={busy}>
            <Icon name="refresh" size={14} /> Refresh
          </button>
          <button className="btn primary sm" onClick={() => void repair()} disabled={busy}>
            <Icon name="wrench" size={14} /> {busy ? "Repairing…" : "Run repair"}
          </button>
        </div>
      </div>

      {pollError ? (
        <div className="offline-banner" role="alert" style={{ marginBottom: 14 }}>
          <Icon name="alert" size={15} />
          <span className="grow">
            Could not reach the daemon: {pollError}. {doctor || inventory ? "Showing the last known snapshot." : "No snapshot yet."}
          </span>
          <button className="btn sm" onClick={() => void refresh({ manual: true })} disabled={busy}>
            <Icon name="refresh" size={13} /> Retry
          </button>
        </div>
      ) : null}

      {lastRepair ? (
        <div className="pill ok" style={{ marginBottom: 14, whiteSpace: "normal" }}>
          <Icon name="check" size={13} /> {lastRepair}
        </div>
      ) : null}

      <section className="section">
        <SectionTitle title="Ledger overview" sub={doctor ? `Last checked ${timeAgo(doctor.generatedAt)} · home ${doctor.home}` : "Loading…"} />
        {loading && !stats ? (
          <div className="grid stats">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} h={86} />
            ))}
          </div>
        ) : stats ? (
          <>
            <div className="grid stats">
              <Stat
                label="Ready model files"
                value={String(artifacts.filter((a) => a.kind === "model" && a.status === "ready").length)}
                sub={formatBytes(stats.modelBytes)}
              />
              <Stat
                label="Downloading"
                value={String(stats.downloading)}
                sub={
                  stats.downloading > 0
                    ? `${formatBytes(stats.partialBytes)} received so far`
                    : partialDownloads.length > 0
                      ? `none active · ${partialDownloads.length} paused/failed`
                      : "nothing in progress"
                }
                tone={stats.downloading === 0 && partialDownloads.length > 0 ? "warn" : undefined}
              />
              <Stat label="Interrupted / failed / missing" value={`${stats.interrupted} / ${stats.failed} / ${stats.missing}`} sub={`${stats.pending} pending`} tone={stats.interrupted + stats.failed + stats.missing > 0 ? "warn" : undefined} />
              <Stat label="Runtime files" value={String(artifacts.filter((a) => a.kind === "runtime").length)} sub={formatBytes(stats.runtimeBytes)} />
            </div>
            <div className="small muted" style={{ marginTop: 10 }}>
              {stats.modelCount} model artifact{stats.modelCount === 1 ? "" : "s"} · {stats.totalArtifacts} tracked total · Free disk{" "}
              {doctor ? formatBytes(doctor.diskFreeBytes) : "—"}
              {doctor?.llamaVersion ? ` · llama.cpp ${doctor.llamaVersion.replace(/^version:\s*/, "")}` : ""}
            </div>
          </>
        ) : null}
      </section>

      <section className="section">
        <SectionTitle title="Health checks" sub="Doctor verifies folders, ledger consistency, runtime availability, partial downloads and split shards." />
        {!doctor ? (
          <Skeleton h={220} />
        ) : (
          <div className="card">
            {doctor.checks.map((c) => {
              const cls = c.status === "pass" ? "ok" : c.status === "warn" ? "warn" : "bad";
              return (
                <div className="check-row" key={c.name}>
                  <span className={cx("check-icon", cls)}>
                    <Icon name={c.status === "pass" ? "check" : "alert"} size={14} />
                  </span>
                  <div className="grow" style={{ minWidth: 0 }}>
                    <div className="row between" style={{ gap: 8 }}>
                      <b className="small">{c.name}</b>
                      {c.status !== "pass" ? <StatusPill kind={cls}>{c.status === "warn" ? "Attention" : "Problem"}</StatusPill> : null}
                    </div>
                    <div className="small muted" style={{ wordBreak: "break-word" }}>
                      {c.detail}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {partialDownloads.length > 0 || orphanPartials.length > 0 || incompleteGroups.length > 0 ? (
        <section className="section">
          <SectionTitle title="Needs attention" sub="These are recoverable: run Repair to reconcile the ledger and clean orphans, or resume from the Model Hub." />
          {partialDownloads.length > 0 ? (
            <div className="card" style={{ marginBottom: 12 }}>
              <div className="card-title">Paused or failed downloads</div>
              <div className="card-sub">Partial data is kept on disk. Resume picks up from where it stopped — nothing is re-downloaded.</div>
              <div style={{ marginTop: 10 }}>
                {partialDownloads.map((a) => {
                  const total = a.expectedBytes ?? 0;
                  const pct = total > 0 ? Math.min(100, Math.round((a.downloadedBytes / total) * 100)) : 0;
                  const gid = a.groupId ?? "";
                  return (
                    <div key={a.id} style={{ padding: "9px 0", borderBottom: "1px solid var(--border)" }}>
                      <div className="row between" style={{ gap: 8, flexWrap: "wrap" }}>
                        <div style={{ minWidth: 0 }}>
                          <div className="small ellipsis"><b>{a.name}</b></div>
                          <div className="tiny muted">
                            {a.status === "failed" ? `Failed: ${a.error ?? "network error"}` : a.error ?? a.status} · {formatBytes(a.downloadedBytes)}
                            {total > 0 ? ` of ${formatBytes(total)} (${pct}%)` : ""}
                          </div>
                        </div>
                        {gid ? (
                          <button
                            className="btn primary sm"
                            disabled={resuming !== null}
                            onClick={() => void resumeDownload(gid, a.name)}
                          >
                            {resuming === gid ? "Resuming…" : "Resume download"}
                          </button>
                        ) : null}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : null}
          {incompleteGroups.length > 0 ? (
            <div className="card" style={{ marginBottom: 12 }}>
              <div className="card-title">Incomplete shard groups</div>
              <div className="card-sub">A split model is missing one or more shard files. Resume it from the Model Hub so the runtime never receives a partial set.</div>
              <div style={{ marginTop: 10 }}>
                {incompleteGroups.map((g) => (
                  <div className="row between" key={g.groupId} style={{ padding: "7px 0", borderBottom: "1px solid var(--border)", gap: 8 }}>
                    <div>
                      <div className="small"><b>{g.name}</b></div>
                      <div className="tiny muted mono">{g.groupId}</div>
                    </div>
                    <span className="pill warn">
                      {g.presentShards} of {g.expectedShards} shards present
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
          {orphanPartials.length > 0 ? (
            <div className="card">
              <div className="card-title">Orphan partial downloads</div>
              <div className="card-sub">Temporary .part files in downloads/ that are not referenced by any ledger entry.  Repair removes them safely.</div>
              <div style={{ marginTop: 10 }}>
                {orphanPartials.map((o) => (
                  <div className="row between" key={o.relPath} style={{ padding: "7px 0", borderBottom: "1px solid var(--border)", gap: 8 }}>
                    <span className="small mono ellipsis" title={o.relPath}>{o.relPath}</span>
                    <span className="pill">{formatBytes(o.bytes)}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </section>
      ) : null}

      <section className="section">
        <SectionTitle title="Artifact ledger" sub="Every managed file is recorded before bytes are written. Statuses are reconciled against disk on startup and on repair." />
        {artifacts.length === 0 ? (
          <Empty title="Ledger is empty" hint="Download a model from the Model Hub and its files will appear here, tracked from the first byte." />
        ) : (
          <div className="card" style={{ overflowX: "auto" }}>
            <table className="ledger">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Kind</th>
                  <th>Status</th>
                  <th>Size</th>
                  <th>Done</th>
                  <th>Updated</th>
                </tr>
              </thead>
              <tbody>
                {artifacts.map((a) => (
                  <tr key={a.id}>
                    <td>
                      <div className="small ellipsis" style={{ maxWidth: 340 }} title={a.relPath}>
                        {a.name || a.filename}
                      </div>
                      <div className="tiny muted ellipsis mono" style={{ maxWidth: 340 }} title={a.relPath}>
                        {a.relPath}
                      </div>
                    </td>
                    <td><span className="pill">{a.kind}</span></td>
                    <td>
                      <StatusPill kind={a.status === "ready" ? "ok" : a.status === "downloading" || a.status === "verifying" ? "accent" : a.status === "failed" || a.status === "missing" ? "bad" : "warn"}>
                        {a.status}
                      </StatusPill>
                      {a.error ? <div className="tiny muted" style={{ maxWidth: 220 }}>{a.error}</div> : null}
                    </td>
                    <td className="small">{a.expectedBytes ? formatBytes(a.expectedBytes) : "—"}</td>
                    <td className="small">{formatBytes(a.downloadedBytes)}</td>
                    <td className="tiny muted" title={formatDate(a.updatedAt)}>{timeAgo(a.updatedAt)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
