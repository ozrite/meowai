import { useCallback, useEffect, useState } from "react";
import { api, apiBase, connectLocal, getKey, setApiBase, setKey } from "../api";
import type { Settings } from "../types";
import { THEMES, type AppCtx } from "../App";
import { Icon } from "../components/Icons";
import { SectionTitle, Skeleton } from "../components/Ui";
import { copyText, cx } from "../lib";
import { errText } from "./Models";

const MODE_KEY = "meowai.mode";
const THEME_KEY = "meowai.theme";

const ENV_HINTS: { key: string; label: string; help: string }[] = [
  { key: "MEOWAI_HOME", label: "Data root", help: "Override the single folder holding models, downloads, DB, logs and cache." },
  { key: "MEOWAI_BIND", label: "Bind address", help: "HTTP listen address. Keep 127.0.0.1 for local-only, use 0.0.0.0 to share on your LAN." },
  { key: "MEOWAI_RESERVE_RAM_MIB", label: "RAM reserve (MiB)", help: "Memory kept free for the OS and your other apps when fitting models." },
  { key: "MEOWAI_IDLE_UNLOAD_SECS", label: "Idle unload (sec)", help: "Seconds of inactivity before a loaded model is unloaded. 0 disables." },
  { key: "MEOWAI_STARTUP_TIMEOUT_SECS", label: "Startup timeout (sec)", help: "How long to wait for llama-server to become healthy." },
  { key: "MEOWAI_HF_ENDPOINT", label: "Hub endpoint", help: "Hugging Face endpoint (or mirror)." },
  { key: "HF_TOKEN", label: "Hub token", help: "Optional read token for gated repositories." },
  { key: "MEOWAI_LOCAL_BOOTSTRAP", label: "Local bootstrap", help: "Allows the desktop app on this machine to fetch a local admin key automatically." },
  { key: "MEOWAI_LLAMA_SERVER", label: "llama-server path", help: "Override auto-detection of the llama.cpp runtime binary." },
];

export default function SettingsPage({ ctx }: { ctx: AppCtx }) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState<"dark" | "light">(
    () => (document.documentElement.dataset.mode as "dark" | "light") || "dark",
  );
  const [theme, setTheme] = useState<string>(() => document.documentElement.dataset.theme || "amethyst");
  const [base, setBase] = useState<string>(() => apiBase() === "" ? "" : apiBase());
  const [token, setToken] = useState<string>("");
  const [busy, setBusy] = useState(false);

  const toast = ctx.toast;
  const load = useCallback(async () => {
    try {
      setSettings(await api.settings());
    } catch (e) {
      toast(errText(e), "bad");
    } finally {
      setLoading(false);
    }
  }, [toast]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const onTheme = () => {
      setTheme(document.documentElement.dataset.theme || "amethyst");
      setMode((document.documentElement.dataset.mode as "dark" | "light") || "dark");
    };
    window.addEventListener("meowai-theme", onTheme);
    return () => window.removeEventListener("meowai-theme", onTheme);
  }, []);

  const applyMode = (next: "dark" | "light") => {
    document.documentElement.dataset.mode = next;
    localStorage.setItem(MODE_KEY, next);
    setMode(next);
    window.dispatchEvent(new Event("meowai-theme"));
  };

  const applyTheme = (id: string) => {
    document.documentElement.dataset.theme = id;
    localStorage.setItem(THEME_KEY, id);
    setTheme(id);
    window.dispatchEvent(new Event("meowai-theme"));
  };

  const copy = async (text: string, label: string) => {
    const ok = await copyText(text);
    ctx.toast(ok ? `${label} copied` : "Could not copy to clipboard", ok ? "ok" : "bad");
  };

  const saveConnection = async () => {
    setBusy(true);
    // Validate the candidate connection before persisting it. A bad URL or key
    // must never strand the app on the Connect screen.
    const prevBase = apiBase();
    const prevKey = getKey() ?? "";
    try {
      setApiBase(base);
      if (token.trim()) setKey(token.trim());
      await api.overview();
      toast("Connection updated.", "ok");
      setToken("");
      await ctx.refresh();
      await load();
    } catch (e) {
      setApiBase(prevBase);
      setKey(prevKey);
      toast(`Could not connect: ${errText(e)}`, "bad");
    } finally {
      setBusy(false);
    }
  };

  const useLocal = async () => {
    setBusy(true);
    const prevBase = apiBase();
    try {
      setApiBase("");
      await connectLocal();
      setBase("");
      setToken("");
      toast("Connected to the local daemon with a fresh desktop key.", "ok");
      await ctx.refresh();
      await load();
    } catch (e) {
      setApiBase(prevBase);
      toast(errText(e), "bad");
    } finally {
      setBusy(false);
    }
  };

  const openaiUrl = ctx.overview?.openaiBaseUrl ?? "http://127.0.0.1:18787/v1";
  const hasKey = !!getKey();

  return (
    <>
      <div className="page-head">
        <div>
          <h2>Settings</h2>
          <p className="muted">
            Appearance and connection options for this browser or desktop shell, plus the daemon’s live runtime configuration.
          </p>
        </div>
        <div className="actions">
          <button className="btn ghost sm" onClick={() => void load()} disabled={busy}>
            <Icon name="refresh" size={14} /> Refresh
          </button>
        </div>
      </div>

      {/* Appearance */}
      <section className="section">
        <SectionTitle title="Appearance" sub="Themes are stored locally in this app. Toggle light / dark any time with ⌘/Ctrl + J." />
        <div className="card">
          <div className="row between" style={{ marginBottom: 14 }}>
            <div>
              <div className="card-title" style={{ marginBottom: 2 }}>Mode</div>
              <div className="small muted">Pick the base palette; accents work with both.</div>
            </div>
            <div className="tabs" role="tablist" aria-label="Color mode">
              <button className={cx(mode === "dark" && "active")} onClick={() => applyMode("dark")} role="tab" aria-selected={mode === "dark"}>
                <Icon name="moon" size={13} /> Dark
              </button>
              <button className={cx(mode === "light" && "active")} onClick={() => applyMode("light")} role="tab" aria-selected={mode === "light"}>
                <Icon name="sun" size={13} /> Light
              </button>
            </div>
          </div>

          <div className="card-title" style={{ marginBottom: 2 }}>Accent theme</div>
          <div className="small muted" style={{ marginBottom: 10 }}>Five original palettes. Changes apply instantly.</div>
          <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))" }}>
            {THEMES.map((t) => (
              <button
                key={t.id}
                className={cx("theme-opt", theme === t.id && "active")}
                onClick={() => applyTheme(t.id)}
                style={{ border: "1px solid var(--border)", padding: "10px 11px" }}
              >
                <span className="theme-dot" style={{ background: t.swatch, width: 18, height: 18 }} />
                <span className="grow">{t.label}</span>
                {theme === t.id ? <Icon name="check" size={14} /> : null}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Connection */}
      <section className="section">
        <SectionTitle
          title="Connection"
          sub="The web UI talks to the local daemon by default. Point it at another MeowAI instance (or a LAN host) with an API key from that instance."
        />
        <div className="card">
          <div className="row" style={{ gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
            <span className={cx("pill", hasKey ? "ok" : "warn")}>
              {hasKey ? "API key stored in this browser" : "No API key yet"}
            </span>
            <span className="pill">Current target: <span className="mono">{apiBase() || "same origin"}</span></span>
          </div>

          <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 12 }}>
            <label className="field">
              API base URL
              <input
                className="input"
                value={base}
                onChange={(e) => setBase(e.target.value)}
                placeholder="Leave empty for same origin, or http://127.0.0.1:18787"
                spellCheck={false}
                autoComplete="off"
              />
            </label>
            <label className="field">
              API key (optional when reconnecting locally)
              <input
                className="input"
                type="password"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="mk_… paste a key from the remote instance"
                spellCheck={false}
                autoComplete="off"
              />
            </label>
          </div>

          <div className="row" style={{ gap: 8, marginTop: 14 }}>
            <button className="btn primary" onClick={() => void saveConnection()} disabled={busy}>
              <Icon name="check" size={14} /> {busy ? "Connecting…" : "Apply connection"}
            </button>
            <button className="btn" onClick={() => void useLocal()} disabled={busy}>
              <Icon name="shield" size={14} /> Use local daemon
            </button>
            <span className="small muted">“Use local daemon” clears the override and fetches a desktop key from loopback.</span>
          </div>
        </div>
      </section>

      {/* OpenAI-compatible API */}
      <section className="section">
        <SectionTitle title="OpenAI-compatible endpoint" sub="Point any SDK, editor or agent at MeowAI. Create and revoke keys on the API Keys page." />
        <div className="card">
          <div className="small muted" style={{ marginBottom: 6 }}>Base URL</div>
          <div className="codeblock">
            {openaiUrl}
            <button className="btn sm copy" onClick={() => void copy(openaiUrl, "Base URL")}>
              <Icon name="copy" size={13} /> Copy
            </button>
          </div>
          <div className="small muted" style={{ margin: "12px 0 6px" }}>Example request</div>
          <div className="codeblock">{`curl ${openaiUrl}/chat/completions \\
  -H "Authorization: Bearer $MEOWAI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "<groupId from Model Hub>",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'`}
            <button
              className="btn sm copy"
              onClick={() =>
                void copy(
                  `curl ${openaiUrl}/chat/completions -H "Authorization: Bearer $MEOWAI_API_KEY" -H "Content-Type: application/json" -d '{"model":"<groupId from Model Hub>","messages":[{"role":"user","content":"Hello!"}],"stream":true}'`,
                  "Example command",
                )
              }
            >
              <Icon name="copy" size={13} /> Copy
            </button>
          </div>
          <p className="small muted" style={{ marginBottom: 0, marginTop: 12 }}>
            Supported routes: <span className="mono">/v1/models</span>, <span className="mono">/v1/chat/completions</span>,{" "}
            <span className="mono">/v1/completions</span>, <span className="mono">/v1/embeddings</span>,{" "}
            <span className="mono">/v1/responses</span>. Streaming (SSE) is passed through, and asking for a model that isn’t
            loaded will load it automatically.
          </p>
        </div>
      </section>

      {/* Daemon runtime */}
      <section className="section">
        <SectionTitle title="Daemon runtime" sub="Read-only view of the running meowd process. Set these as environment variables before starting the daemon." />
        {loading && !settings ? (
          <div className="grid cards">
            <Skeleton h={150} />
            <Skeleton h={150} />
          </div>
        ) : settings ? (
          <>
            <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 12, marginBottom: 14 }}>
              <div className="card">
                <div className="card-title"><Icon name="disk" size={15} /> Data root</div>
                <div className="small muted" style={{ marginBottom: 8 }}>One folder holds everything MeowAI creates, so uninstalling is a clean, scoped removal.</div>
                <div className="codeblock" style={{ whiteSpace: "pre-wrap", wordBreak: "break-all" }}>
                  {settings.home}
                  <button className="btn sm copy" onClick={() => void copy(settings.home, "Path")}>
                    <Icon name="copy" size={13} /> Copy
                  </button>
                </div>
              </div>
              <div className="card">
                <div className="card-title"><Icon name="globe" size={15} /> Daemon listen address</div>
                <div className="small muted" style={{ marginBottom: 8 }}>Loopback only by default. Change with <span className="mono">MEOWAI_BIND</span>.</div>
                <div className="codeblock">{settings.bind}</div>
                <div className="row" style={{ gap: 6, marginTop: 10 }}>
                  <span className="pill">v{settings.version}</span>
                  <span className="pill accent">{settings.license}</span>
                  <span className={cx("pill", settings.localBootstrapEnabled ? "ok" : "warn")}>
                    {settings.localBootstrapEnabled ? "Local bootstrap on" : "Local bootstrap off"}
                  </span>
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title"><Icon name="settings" size={15} /> Effective values</div>
              <div className="card-sub">Change these with environment variables (shown below) and restart the daemon.</div>
              <div className="check-row">
                <div className="check-icon ok"><Icon name="check" size={13} /></div>
                <div className="grow">
                  <b>Reserve {settings.reserveRamMib} MiB RAM</b>
                  <div className="small muted">Memory kept free for the OS when the Fit Engine scores a model · <span className="mono">MEOWAI_RESERVE_RAM_MIB</span></div>
                </div>
              </div>
              <div className="check-row">
                <div className="check-icon ok"><Icon name="check" size={13} /></div>
                <div className="grow">
                  <b>Idle unload after {settings.idleUnloadSecs === 0 ? "never" : `${settings.idleUnloadSecs}s`}</b>
                  <div className="small muted">A loaded model is released after this much inactivity · <span className="mono">MEOWAI_IDLE_UNLOAD_SECS</span></div>
                </div>
              </div>
              <div className="check-row">
                <div className="check-icon ok"><Icon name="check" size={13} /></div>
                <div className="grow">
                  <b>Model startup timeout {settings.startupTimeoutSecs}s</b>
                  <div className="small muted">Time allowed for llama-server to report healthy · <span className="mono">MEOWAI_STARTUP_TIMEOUT_SECS</span></div>
                </div>
              </div>
              <div className="check-row">
                <div className={cx("check-icon", settings.hfTokenConfigured ? "ok" : "warn")}>
                  <Icon name={settings.hfTokenConfigured ? "check" : "alert"} size={13} />
                </div>
                <div className="grow">
                  <b>Hub endpoint: <span className="mono">{settings.hfEndpoint}</span></b>
                  <div className="small muted">
                    {settings.hfTokenConfigured ? "HF_TOKEN is configured for gated repositories." : "No HF_TOKEN set. Gated repos cannot be fetched until you add one."}
                  </div>
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="card small muted">Could not read daemon settings. Check that the daemon is running.</div>
        )}
      </section>

      <section className="section">
        <SectionTitle title="Environment reference" sub="Every variable is optional. Defaults work out of the box." />
        <div className="card">
          {ENV_HINTS.map((e) => (
            <div className="check-row" key={e.key}>
              <div className="check-icon ok"><Icon name="settings" size={13} /></div>
              <div className="grow">
                <b className="mono">{e.key}</b> <span className="muted small">· {e.label}</span>
                <div className="small muted">{e.help}</div>
              </div>
            </div>
          ))}
          <div className="small muted" style={{ marginTop: 10 }}>
            See <span className="mono">.env.example</span> in the repository for the same list, plus details in <span className="mono">docs/</span>.
          </div>
        </div>
      </section>
    </>
  );
}
