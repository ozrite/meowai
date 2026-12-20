import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { CatLogo, Icon } from "./components/Icons";
import { ProgressBar, StatusPill } from "./components/Ui";
import type { Overview } from "./types";
import { api, apiBase, connectLocal, getKey, setApiBase, setKey, ApiError } from "./api";
import { errText } from "./pages/Models";
import { useLive } from "./live";
import { formatBytes } from "./lib";
import ChatPage from "./pages/Chat";
import ModelsPage from "./pages/Models";
import KeysPage from "./pages/Keys";
import ExtensionsPage from "./pages/Extensions";
import ActivityPage from "./pages/Activity";
import SettingsPage from "./pages/Settings";

export interface AppCtx {
  overview: Overview | null;
  refresh: () => Promise<void>;
  toast: (msg: string, kind?: "ok" | "bad" | "info") => void;
  /** `openModel(groupId?)`: with an id, select that model and open Chat; without, open Model Hub. */
  openModel: (groupId?: string) => void;
  /** False while the daemon cannot be reached (last overview kept for display). */
  online: boolean;
}

export type Page = "chat" | "models" | "keys" | "extensions" | "activity" | "settings";

const PAGES: { id: Page; label: string; icon: Parameters<typeof Icon>[0]["name"]; title: string; group: "workspace" | "system" }[] = [
  { id: "chat", label: "Chat", icon: "chat", title: "Chat", group: "workspace" },
  { id: "models", label: "Model Hub", icon: "models", title: "Model Hub", group: "workspace" },
  { id: "keys", label: "API Keys", icon: "keys", title: "API Keys", group: "workspace" },
  { id: "extensions", label: "Extensions", icon: "extensions", title: "Extensions", group: "system" },
  { id: "activity", label: "Storage & Health", icon: "pulse", title: "Storage & Health", group: "system" },
  { id: "settings", label: "Settings", icon: "settings", title: "Settings", group: "system" },
];

export function statusPillFor(overview: Overview | null, online = true): ReactNode {
  if (!overview) return <StatusPill kind="warn">Connecting</StatusPill>;
  if (!online) return <StatusPill kind="bad">Daemon offline</StatusPill>;
  return overview.loaded ? (
    <StatusPill kind="ok">{overview.loaded.streaming ? "Stream live" : "Model live"}</StatusPill>
  ) : (
    <StatusPill kind="accent">Idle · ready</StatusPill>
  );
}

export function Sidebar({
  page,
  setPage,
  ctx,
  mode,
  onToggleTheme,
  themeOpen,
  setThemeOpen,
  sidebarOpen,
  setSidebarOpen,
}: {
  page: Page;
  setPage: (p: Page) => void;
  ctx: AppCtx;
  mode: "dark" | "light";
  onToggleTheme: () => void;
  themeOpen: boolean;
  setThemeOpen: (v: boolean) => void;
  sidebarOpen: boolean;
  setSidebarOpen: (v: boolean) => void;
}) {
  const o = ctx.overview;
  const hw = o?.hardware;
  const themeRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!themeOpen) return;
    const onDown = (e: MouseEvent) => {
      if (themeRef.current && !themeRef.current.contains(e.target as Node)) setThemeOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [themeOpen, setThemeOpen]);
  const ramUsed = hw ? Math.max(0, hw.totalRamBytes - hw.availableRamBytes) : 0;
  const ramPct = hw && hw.totalRamBytes ? Math.min(100, (ramUsed / hw.totalRamBytes) * 100) : 0;
  const diskPct = hw && hw.diskTotalBytes ? Math.min(100, ((hw.diskTotalBytes - hw.diskFreeBytes) / hw.diskTotalBytes) * 100) : 0;
  const groups = (list: Page[]) =>
    PAGES.filter((p) => list.includes(p.id)).map((p) => {
      const active = page === p.id;
      const badge = p.id === "models" ? o?.stats.modelCount : p.id === "activity" && o && (o.loaded || o.activeDownloads.length) ? o.activeDownloads.length || undefined : undefined;
      return (
        <button
          key={p.id}
          className={`nav-item ${active ? "active" : ""}`}
          onClick={() => {
            setPage(p.id);
            // The sidebar is an overlay drawer on narrow viewports only;
            // on desktop it stays open until the user collapses it.
            if (window.innerWidth <= 820) setSidebarOpen(false);
          }}
        >
          <Icon name={p.icon} size={17} />
          <span>{p.label}</span>
          {badge ? <span className="nav-badge">{badge}</span> : null}
        </button>
      );
    });

  return (
    <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
      <div className="brand">
        <CatLogo size={36} />
        <div>
          <div className="brand-name">
            Meow<em>AI</em>
          </div>
          <div className="brand-sub">Local inference studio</div>
        </div>
      </div>

      <div className="nav-label">Workspace</div>
      {groups(["chat", "models", "keys"])}
      <div className="nav-label">System</div>
      {groups(["extensions", "activity", "settings"])}

      <div className="sidebar-spacer" />

      {hw ? (
        <div className="sidebar-card" title={`${hw.cpuName} · ${hw.physicalCores}C/${hw.logicalCores}T`}>
          <b>
            <Icon name="cpu" size={14} /> {hw.unifiedMemory ? "Unified memory" : "System memory"}
          </b>
          <div className="row between tiny">
            <span>RAM in use</span>
            <span className="mono">
              {fmtGiB(ramUsed)} / {fmtGiB(hw.totalRamBytes)}
            </span>
          </div>
          <div className={`meter ${ramPct > 88 ? "bad" : ramPct > 72 ? "warn" : ""}`}>
            <span style={{ width: `${ramPct}%` }} />
          </div>
          <div className="row between tiny" style={{ marginTop: 8 }}>
            <span>Disk in use</span>
            <span className="mono">
              {fmtGiB(hw.diskTotalBytes - hw.diskFreeBytes)} / {fmtGiB(hw.diskTotalBytes)}
            </span>
          </div>
          <div className={`meter ${diskPct > 92 ? "bad" : diskPct > 80 ? "warn" : ""}`}>
            <span style={{ width: `${diskPct}%` }} />
          </div>
          <div className="tiny" style={{ marginTop: 8 }}>
            {hw.arch} · {hw.os} · {o?.license}
          </div>
        </div>
      ) : null}

      <div className="sidebar-foot">
        <button className="btn ghost sm grow" onClick={onToggleTheme} title="Toggle light / dark (⌘/Ctrl+J)">
          <Icon name={mode === "dark" ? "sun" : "moon"} size={15} />
          {mode === "dark" ? "Light mode" : "Dark mode"}
        </button>
        <div style={{ position: "relative" }} ref={themeRef}>
          <button className="btn ghost sm icon" onClick={() => setThemeOpen(!themeOpen)} title="Accent theme" aria-label="Accent theme" aria-expanded={themeOpen}>
            <span className="theme-dot" style={{ background: "linear-gradient(135deg, var(--accent), var(--accent-2))" }} />
          </button>
          {themeOpen ? (
            <div className="popover" style={{ bottom: 40, left: 0 }}>
              <div className="small muted" style={{ fontWeight: 700, marginBottom: 6 }}>Accent theme</div>
              {THEMES.map((t) => (
                <button
                  key={t.id}
                  className={`theme-opt ${document.documentElement.dataset.theme === t.id ? "active" : ""}`}
                  onClick={() => {
                    document.documentElement.dataset.theme = t.id;
                    localStorage.setItem("meowai.theme", t.id);
                    window.dispatchEvent(new Event("meowai-theme"));
                    setThemeOpen(false);
                  }}
                >
                  <span className="theme-dot" style={{ background: t.swatch }} />
                  {t.label}
                </button>
              ))}
            </div>
          ) : null}
        </div>
      </div>
    </aside>
  );
}

export const THEMES = [
  { id: "unsloth", label: "Unsloth", swatch: "linear-gradient(135deg,#94e970,#f6d160)" },
  { id: "amethyst", label: "Amethyst", swatch: "linear-gradient(135deg,#8a6cff,#52cfff)" },
  { id: "ocean", label: "Ocean", swatch: "linear-gradient(135deg,#3a8bff,#38d6cc)" },
  { id: "jade", label: "Jade", swatch: "linear-gradient(135deg,#20b27f,#4abee8)" },
  { id: "ember", label: "Ember", swatch: "linear-gradient(135deg,#e8863a,#f25671)" },
  { id: "sakura", label: "Sakura", swatch: "linear-gradient(135deg,#e26098,#a670ff)" },
];

export function fmtGiB(bytes: number): string {
  if (!Number.isFinite(bytes)) return "—";
  const gib = bytes / 1024 ** 3;
  return gib >= 100 ? `${gib.toFixed(0)} GB` : `${gib.toFixed(1)} GB`;
}

/** macOS memory-pressure level (1 normal, 2 warning, 4 critical) → human label. */
export function pressureLabel(level: number | null | undefined): string {
  if (level === 1) return "Normal";
  if (level === 2) return "Warning";
  if (level === 4) return "Critical";
  if (level == null) return "—";
  return `Level ${level}`;
}

export function pressureTone(level: number | null | undefined): "ok" | "warn" | "bad" | "outline" {
  if (level === 1) return "ok";
  if (level === 2) return "warn";
  if (level === 4) return "bad";
  return "outline";
}

export function Topbar({
  page,
  ctx,
  pulseOpen,
  setPulseOpen,
  onMenu,
  onHelp,
}: {
  page: Page;
  ctx: AppCtx;
  pulseOpen: boolean;
  setPulseOpen: (v: boolean) => void;
  onMenu: () => void;
  onHelp: () => void;
}) {
  const meta = PAGES.find((p) => p.id === page)!;
  const o = ctx.overview;
  const loaded = o?.loaded;
  return (
    <header className="topbar">
      <button
        className="btn ghost icon menu-btn"
        onClick={onMenu}
        aria-label="Toggle navigation"
        title="Toggle sidebar"
      >
        <Icon name="menu" />
      </button>
      <h1>{meta.title}</h1>
      <span className="crumb hide-sm">
        {o ? `${o.home}${loaded ? ` · ${loaded.displayName}` : ""}` : ""}
      </span>
      <div className="topbar-right">
        {o?.activeDownloads.length ? (
          <button className="pill warn" title="Active downloads — open Model Hub" onClick={() => ctx.openModel()}>
            <Icon name="download" size={12} />{" "}
            {(() => {
              const live = o.downloads ?? [];
              const pct = live.length ? Math.round(Math.max(...live.map((d) => d.progress)) * 100) : null;
              if (pct == null) return `${o.activeDownloads.length} downloading`;
              return live.length > 1 ? `${live.length} downloading · ${pct}%` : `Downloading ${pct}%`;
            })()}
          </button>
        ) : null}
        {statusPillFor(o, ctx.online)}
        <button
          className={`btn ghost sm ${pulseOpen ? "active" : ""}`}
          onClick={() => setPulseOpen(!pulseOpen)}
          title="Resource monitor"
          aria-label="Resource monitor"
          aria-pressed={pulseOpen}
        >
          <Icon name="pulse" size={15} /> <span className="hide-sm">Pulse</span>
        </button>
        <button className="btn ghost sm icon" onClick={onHelp} title="About MeowAI" aria-label="About MeowAI">
          <Icon name="spark" size={16} />
        </button>
      </div>
    </header>
  );
}

/**
 * Persistent strip under the top bar that shows every active download with a
 * live progress bar, percentage, byte counters and a shortcut to the Model Hub.
 * Visible on all pages so progress never hides behind navigation.
 */
export function DownloadShelf({ ctx }: { ctx: AppCtx }) {
  const items = ctx.overview?.downloads ?? [];
  if (!items.length) return null;
  return (
    <div className="download-shelf" aria-label="Active downloads">
      {items.map((d) => (
        <div className="download-shelf-row" key={d.groupId}>
          <Icon name="download" size={14} />
          <span className="dl-name ellipsis" title={d.name}>
            {d.name}
          </span>
          <ProgressBar value={d.progress * 100} label={`${d.name} download progress`} />
          <span className="dl-meta mono">
            {d.status === "verifying" ? "Verifying…" : null}
            {formatBytes(d.downloadedBytes)} / {formatBytes(d.totalBytes)}
          </span>
          <button className="btn ghost sm" onClick={() => ctx.openModel()} title="Open Model Hub">
            View
          </button>
        </div>
      ))}
    </div>
  );
}

export function PulsePanel({ ctx, onClose }: { ctx: AppCtx; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const o = ctx.overview;
  const hw = o?.hardware;
  const loaded = o?.loaded;
  const live = useLive();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!live.pending) return;
    setNow(Date.now());
    const t = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(t);
  }, [live.pending, live.startedAt]);
  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node) && !(e.target as HTMLElement).closest(".topbar")) onClose();
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [onClose]);
  if (!hw || !o) return null;
  const elapsedMs = live.pending ? Math.max(0, now - live.startedAt) : 0;
  const liveTokens = Math.round(live.textLen / 4);
  const tokPerSec = live.pending && elapsedMs >= 700 ? liveTokens / (elapsedMs / 1000) : null;
  const gpu = hw.gpus[0];
  const prim = loaded ? `${loaded.groupId.slice(0, 12)}…` : "None";
  return (
    <div className="pulse-panel" ref={ref}>
      <div className="row between" style={{ marginBottom: 8 }}>
        <b className="row" style={{ gap: 6 }}>
          <Icon name="pulse" size={15} /> Live Pulse
        </b>
        <button className="btn ghost icon sm" onClick={onClose} aria-label="Close Pulse">
          <Icon name="x" size={14} />
        </button>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="spark" size={13} /> Model</span>
        <span className="v ellipsis" style={{ maxWidth: 175 }} title={loaded?.displayName}>{loaded?.displayName ?? "Not loaded"}</span>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="shield" size={13} /> Fit</span>
        <span className="v">{loaded?.fitLabel ?? "—"}</span>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="gpu" size={13} /> GPU</span>
        <span className="v ellipsis" style={{ maxWidth: 175 }} title={gpu?.name}>{gpu ? `${gpu.name} · ${gpu.backend}` : "CPU only"}</span>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="cpu" size={13} /> RAM free</span>
        <span className="v mono">{fmtGiB(hw.availableRamBytes)} / {fmtGiB(hw.totalRamBytes)}</span>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="alert" size={13} /> Pressure</span>
        <span className="v">
          <span className={`pill ${pressureTone(hw.memoryPressureLevel)}`}>{pressureLabel(hw.memoryPressureLevel)}</span>
        </span>
      </div>
      {hw.swapTotalBytes ? (
        <div className="pulse-row">
          <span className="k"><Icon name="disk" size={13} /> Swap used</span>
          <span className="v mono">{fmtGiB(hw.swapUsedBytes ?? 0)} / {fmtGiB(hw.swapTotalBytes)}</span>
        </div>
      ) : null}
      <div className="pulse-row">
        <span className="k"><Icon name="disk" size={13} /> Disk free</span>
        <span className="v mono">{fmtGiB(hw.diskFreeBytes)}</span>
      </div>
      <div className="meter" style={{ marginTop: 6 }}>
        <span style={{ width: `${Math.min(100, (1 - hw.availableRamBytes / Math.max(1, hw.totalRamBytes)) * 100)}%` }} />
      </div>
      <div style={{ height: 10 }} />
      <div className="pulse-row">
        <span className="k"><Icon name="chat" size={13} /> Context</span>
        <span className="v mono">{loaded ? loaded.contextSize.toLocaleString() : "—"} tokens</span>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="refresh" size={13} /> Speed</span>
        <span className="v mono">
          {live.pending
            ? tokPerSec
              ? `~${tokPerSec.toFixed(1)} tok/s`
              : `${live.textLen.toLocaleString()} chars…`
            : "idle"}
        </span>
      </div>
      <div className="pulse-row">
        <span className="k"><Icon name="spark" size={13} /> {live.pending ? live.phase || "Working" : "Turn time"}</span>
        <span className="v mono">{live.pending ? `${(elapsedMs / 1000).toFixed(1)} s` : "—"}</span>
      </div>
      <div className="pulse-row">
        <span className="k">Port · PID</span>
        <span className="v mono">{loaded ? `${loaded.port} · ${loaded.pid ?? "—"}` : "—"}</span>
      </div>
      <div className="pulse-row">
        <span className="k">Engine</span>
        <span className="v mono">
          {o.loaded?.streaming
            ? `${o.loaded.modeLabel ?? "MeowAI Stream"}${o.loaded.cacheMib ? ` · ${(o.loaded.cacheMib / 1024).toFixed(1)} GB cache` : ""}`
            : o.llamaServer
              ? "llama.cpp"
              : "missing"}
        </span>
      </div>
      <div className="tiny muted" style={{ marginTop: 8 }}>
        Loaded <span className="mono">{prim}</span>. Everything runs on this machine; prompts never leave your network.
      </div>
    </div>
  );
}

export function HelpModal({ ctx, onClose }: { ctx: AppCtx; onClose: () => void }) {
  const o = ctx.overview;
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal narrow">
        <div className="modal-head">
          <CatLogo size={38} />
          <div>
            <h3>MeowAI <span className="pill accent">{o?.version ?? "0.1.0"}</span></h3>
            <div className="small muted">MIT licensed · local-first · open source</div>
          </div>
          <button className="btn ghost icon x" onClick={onClose} aria-label="Close">
            <Icon name="x" />
          </button>
        </div>
        <p className="small" style={{ color: "var(--text-2)" }}>
          A calmer way to run open models. MeowAI pairs a Rust inference daemon with this studio: it plans memory before
          loading, fits what it can in VRAM, offloads the rest, and keeps your laptop usable. Your models, downloads, cache,
          database and logs live in <span className="mono">{o?.home ?? "~/.meowai"}</span>.
        </p>
        <div className="small muted" style={{ marginTop: 12, lineHeight: 1.8 }}>
          <div><b style={{ color: "var(--text)" }}>Model Hub</b> — search Hugging Face GGUF repos, pick a fit-ranked quantization, resume safely.</div>
          <div><b style={{ color: "var(--text)" }}>API Keys</b> — OpenAI-compatible endpoint at <span className="mono">{o?.openaiBaseUrl ?? "http://127.0.0.1:18787/v1"}</span>.</div>
          <div><b style={{ color: "var(--text)" }}>Pulse</b> — watch RAM, disk, fit and speed while you chat.</div>
          <div><b style={{ color: "var(--text)" }}>Themes</b> — light/dark plus 5 accents; toggle with ⌘/Ctrl + J.</div>
        </div>
        <div className="row" style={{ marginTop: 18 }}>
          <span className="pill ok">● 100% local</span>
          <span className="pill accent">OpenAI compatible</span>
          <span className="pill">No telemetry</span>
          <span className="pill">MIT</span>
        </div>
      </div>
    </div>
  );
}

interface ToastItem {
  id: number;
  kind: "ok" | "bad" | "info";
  msg: string;
}

const MODE_KEY = "meowai.mode";
const THEME_KEY = "meowai.theme";

export default function App() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [page, setPage] = useState<Page>("chat");
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [mode, setMode] = useState<"dark" | "light">(() => {
    const saved = localStorage.getItem(MODE_KEY);
    return saved === "light" ? "light" : "dark";
  });
  const [themeOpen, setThemeOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => window.innerWidth > 820);
  const [pulseOpen, setPulseOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [connected, setConnected] = useState<boolean>(() => !!getKey());
  const [online, setOnline] = useState(true);
  const [booted, setBooted] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [manualBase, setManualBase] = useState("");
  const [manualKey, setManualKey] = useState("");
  const toastSeq = useRef(0);

  // Apply the base palette.
  useEffect(() => {
    document.documentElement.dataset.mode = mode;
    localStorage.setItem(MODE_KEY, mode);
  }, [mode]);

  // Restore accent theme on first mount and follow changes made in Sidebar/Settings.
  useEffect(() => {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved && THEMES.some((t) => t.id === saved)) document.documentElement.dataset.theme = saved;
    const sync = () => {
      const m = document.documentElement.dataset.mode;
      if (m === "dark" || m === "light") setMode(m);
    };
    window.addEventListener("meowai-theme", sync);
    return () => window.removeEventListener("meowai-theme", sync);
  }, []);

  // Keep the sidebar sensible across the drawer breakpoint: desktop starts
  // open, narrow viewports start collapsed and use the hamburger to open it.
  useEffect(() => {
    const mq = window.matchMedia("(max-width: 820px)");
    const onChange = () => setSidebarOpen(!mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const toggleTheme = useCallback(() => {
    setMode((m) => (m === "dark" ? "light" : "dark"));
  }, []);

  const toast = useCallback((msg: string, kind: "ok" | "bad" | "info" = "info") => {
    const id = ++toastSeq.current;
    setToasts((ts) => [...ts.slice(-3), { id, kind, msg }]);
    window.setTimeout(() => {
      setToasts((ts) => ts.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  const openModel = useCallback((groupId?: string) => {
    if (groupId) {
      try {
        localStorage.setItem("meowai.selectedModel", groupId);
      } catch {
        /* private mode — Chat will still follow the loaded model */
      }
      window.dispatchEvent(new CustomEvent("meowai-model-select", { detail: groupId }));
      setPage("chat");
    } else {
      setPage("models");
    }
    if (window.innerWidth <= 820) setSidebarOpen(false);
  }, []);

  const onlineRef = useRef(true);
  const refresh = useCallback(async (manual = false) => {
    try {
      const o = await api.overview();
      setOverview(o);
      setConnected(true);
      setOnline(true);
      if (manual && !onlineRef.current) toast("Reconnected to the MeowAI daemon.", "ok");
      onlineRef.current = true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        // The daemon no longer recognizes the stored key. The boot flow can
        // fetch a fresh local one; for remote instances the user reconnects.
        setConnected(false);
        setConnectError("The daemon did not accept the saved API key. Reconnect below.");
      } else {
        // Network error or 5xx: keep the last overview visible and flag it.
        setOnline(false);
        onlineRef.current = false;
        if (manual) toast("Still offline — make sure the MeowAI daemon is running.", "bad");
      }
    }
  }, [toast]);

  // Reflect the current page in the tab / window title.
  useEffect(() => {
    const meta = PAGES.find((p) => p.id === page);
    document.title = connected && meta ? `${meta.title} · MeowAI` : "MeowAI";
  }, [page, connected]);

  // First connection: reuse an existing key or fetch the local desktop key.
  useEffect(() => {
    let cancelled = false;
    const boot = async () => {
      setConnecting(true);
      try {
        if (!getKey()) await connectLocal();
        const o = await api.overview();
        if (cancelled) return;
        setOverview(o);
        setConnected(true);
        setOnline(true);
        setConnectError(null);
      } catch (e) {
        if (cancelled) return;
        setConnected(false);
        setConnectError(errText(e));
      } finally {
        if (!cancelled) {
          setConnecting(false);
          setBooted(true);
        }
      }
    };
    void boot();
    return () => {
      cancelled = true;
    };
  }, []);

  // Poll the daemon overview while connected and the tab is visible.
  useEffect(() => {
    if (!connected) return;
    void refresh();
    const t = window.setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, 3000);
    return () => window.clearInterval(t);
  }, [connected, refresh]);

  // Global shortcuts: ⌘/Ctrl+J toggles light/dark, Escape closes overlays.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "j") {
        e.preventDefault();
        toggleTheme();
      } else if (e.key === "Escape") {
        setThemeOpen(false);
        setHelpOpen(false);
        setPulseOpen(false);
        if (window.innerWidth <= 820) setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleTheme]);

  const ctx: AppCtx = useMemo(
    () => ({ overview, refresh, toast, openModel, online }),
    [overview, refresh, toast, openModel, online],
  );

  const connectLocalNow = async () => {
    if (connecting) return;
    const prevBase = apiBase();
    const prevKey = getKey() ?? "";
    setConnecting(true);
    setConnectError(null);
    try {
      setApiBase("");
      await connectLocal();
      const o = await api.overview();
      setOverview(o);
      setConnected(true);
      setOnline(true);
    } catch (e) {
      // Never leave a half-applied connection behind.
      setApiBase(prevBase);
      setKey(prevKey);
      setConnectError(errText(e));
    } finally {
      setConnecting(false);
    }
  };

  const connectManual = async () => {
    if (connecting) return;
    if (!manualKey.trim()) {
      setConnectError("Paste an API key from the MeowAI instance you want to reach.");
      return;
    }
    const prevBase = apiBase();
    const prevKey = getKey() ?? "";
    setConnecting(true);
    setConnectError(null);
    try {
      setApiBase(manualBase);
      setKey(manualKey.trim());
      const o = await api.overview();
      setOverview(o);
      setConnected(true);
      setOnline(true);
      setManualKey("");
      setManualBase("");
    } catch (e) {
      // Roll back so a typo never bricks the next launch.
      setApiBase(prevBase);
      setKey(prevKey);
      setConnectError(errText(e));
    } finally {
      setConnecting(false);
    }
  };

  if (!connected) {
    return (
      <div className="connect-wrap">
        <div className="connect-card">
          <CatLogo size={46} />
          <h1>
            Meow<em style={{ fontStyle: "normal", color: "var(--accent)" }}>AI</em>
          </h1>
          <p>
            {booted
              ? "Connect to the MeowAI daemon. On this machine, one click is enough."
              : "Starting your local inference studio…"}
          </p>

          {!booted ? (
            <div className="row" style={{ gap: 8, color: "var(--muted)" }}>
              <span className="spin" style={{ display: "inline-flex" }}>
                <Icon name="refresh" size={15} />
              </span>
              Looking for the local daemon…
            </div>
          ) : (
            <>
              <button className="btn primary" style={{ width: "100%" }} onClick={() => void connectLocalNow()} disabled={connecting}>
                <Icon name="shield" size={15} /> {connecting ? "Connecting…" : "Connect to local daemon"}
              </button>
              {connectError ? <div className="connect-error">{connectError}</div> : null}

              <div className="divider">or connect manually</div>
              <form
                className="stack"
                style={{ display: "grid", gap: 8 }}
                onSubmit={(e) => {
                  e.preventDefault();
                  void connectManual();
                }}
              >
                <label className="field">
                  API base URL
                  <input
                    className="input"
                    value={manualBase}
                    onChange={(e) => setManualBase(e.target.value)}
                    placeholder="http://127.0.0.1:18787"
                    spellCheck={false}
                    autoComplete="off"
                  />
                </label>
                <label className="field">
                  API key
                  <input
                    className="input"
                    type="password"
                    value={manualKey}
                    onChange={(e) => setManualKey(e.target.value)}
                    placeholder="mk_…"
                    spellCheck={false}
                    autoComplete="off"
                  />
                </label>
                <button className="btn" type="submit" disabled={connecting || !manualKey.trim()}>
                  {connecting ? "Connecting…" : "Connect"}
                </button>
              </form>

              <p className="tiny muted" style={{ marginTop: 14, marginBottom: 0 }}>
                Local bootstrap is loopback-only. For a remote daemon, create a key on its API Keys page and allow the bind
                address with <span className="mono">MEOWAI_BIND</span>.
              </p>
            </>
          )}
        </div>
        <div className="toast-wrap">
          {toasts.map((t) => (
            <div key={t.id} className={`toast ${t.kind}`}>
              <Icon name={t.kind === "ok" ? "check" : t.kind === "bad" ? "alert" : "spark"} size={15} />
              <span>{t.msg}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  const flush = page === "chat";
  return (
    <div className={`app${sidebarOpen ? "" : " sidebar-collapsed"}`}>
      {sidebarOpen ? <div className="sidebar-scrim" onClick={() => setSidebarOpen(false)} aria-hidden="true" /> : null}
      <Sidebar
        page={page}
        setPage={setPage}
        ctx={ctx}
        mode={mode}
        onToggleTheme={toggleTheme}
        themeOpen={themeOpen}
        setThemeOpen={setThemeOpen}
        sidebarOpen={sidebarOpen}
        setSidebarOpen={setSidebarOpen}
      />
      <div className="main">
        <Topbar
          page={page}
          ctx={ctx}
          pulseOpen={pulseOpen}
          setPulseOpen={setPulseOpen}
          onMenu={() => setSidebarOpen((v) => !v)}
          onHelp={() => setHelpOpen(true)}
        />
        <DownloadShelf ctx={ctx} />
        {!ctx.online ? (
          <div className="offline-banner" role="status">
            <Icon name="alert" size={14} />
            <span>Lost connection to the MeowAI daemon — showing the last snapshot. Retrying automatically…</span>
            <button className="btn sm" onClick={() => void refresh(true)}>
              Retry now
            </button>
          </div>
        ) : null}
        <div className={`content${flush ? " flush" : ""}`}>
          {page === "chat" ? <ChatPage ctx={ctx} /> : null}
          {page === "models" ? <ModelsPage ctx={ctx} /> : null}
          {page === "keys" ? <KeysPage ctx={ctx} /> : null}
          {page === "extensions" ? <ExtensionsPage ctx={ctx} /> : null}
          {page === "activity" ? <ActivityPage ctx={ctx} /> : null}
          {page === "settings" ? <SettingsPage ctx={ctx} /> : null}
        </div>
      </div>

      {pulseOpen ? <PulsePanel ctx={ctx} onClose={() => setPulseOpen(false)} /> : null}
      {helpOpen ? <HelpModal ctx={ctx} onClose={() => setHelpOpen(false)} /> : null}

      <div className="toast-wrap">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>
            <Icon name={t.kind === "ok" ? "check" : t.kind === "bad" ? "alert" : "spark"} size={15} />
            <span>{t.msg}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
