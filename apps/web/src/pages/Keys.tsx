import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { AppCtx } from "../App";
import { Icon } from "../components/Icons";
import { Empty, Modal, SectionTitle, Skeleton, StatusPill } from "../components/Ui";
import type { PublicKey } from "../types";
import { copyText, cx, formatDate, timeAgo } from "../lib";

const SCOPE_HELP: Record<string, string> = {
  chat: "Call /v1/chat/completions, /v1/completions, /v1/embeddings and /v1/responses",
  "models:read": "List and inspect ready models",
  "models:download": "Start, pause and resume Hugging Face downloads",
  extensions: "Read and edit feature, MCP and skill definitions",
  admin: "Manage models, API keys, repair tools and every admin endpoint",
};

const QUICK = [
  { label: "Chat only", scopes: ["chat"] },
  { label: "Agent (models + chat)", scopes: ["chat", "models:read"] },
  { label: "Full control", scopes: ["chat", "models:read", "models:download", "extensions", "admin"] },
];

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export default function KeysPage({ ctx }: { ctx: AppCtx }) {
  const [keys, setKeys] = useState<PublicKey[]>([]);
  const [scopes, setScopes] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [name, setName] = useState("");
  const [selected, setSelected] = useState<string[]>(["chat", "models:read"]);
  const [created, setCreated] = useState<{ key: string; record: PublicKey; notice: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirmId, setConfirmId] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await api.keys();
      setKeys(res.keys);
      setScopes(res.availableScopes);
      setSelected((prev) => (prev.length ? prev : res.availableScopes.filter((s) => s === "chat" || s === "models:read")));
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setLoading(false);
    }
  }, [ctx]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const base = ctx.overview?.openaiBaseUrl ?? "http://127.0.0.1:18787/v1";
  const root = base.replace(/\/v1$/, "");

  const create = async () => {
    if (!name.trim()) {
      ctx.toast("Give the key a name so you know where it is used.", "info");
      return;
    }
    if (selected.length === 0) {
      ctx.toast("Choose at least one scope.", "info");
      return;
    }
    setBusy(true);
    try {
      const res = await api.createKey(name.trim(), selected);
      setCreated(res);
      setName("");
      await refresh();
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(false);
    }
  };

  const revoke = async (k: PublicKey) => {
    setBusy(true);
    try {
      await api.revokeKey(k.id);
      ctx.toast(`Revoked ${k.name}.`, "ok");
      if (created?.record.id === k.id) setCreated(null);
      await refresh();
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setBusy(false);
      setConfirmId(null);
    }
  };

  const active = keys.filter((k) => !k.revoked);
  const revoked = keys.filter((k) => k.revoked);

  const curlSnippet = `curl ${base}/chat/completions \\
  -H "Authorization: Bearer $MEOWAI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Hello MeowAI"}],
    "stream": true
  }'`;

  const pythonSnippet = `from openai import OpenAI

client = OpenAI(base_url="${base}", api_key="mk_...")
resp = client.chat.completions.create(
    model="auto",  # or a ready model's group id
    messages=[{"role": "user", "content": "Hello MeowAI"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="")`;

  return (
    <>
      <div className="page-head">
        <div>
          <h2>API Keys</h2>
          <p className="muted">
            MeowAI speaks the OpenAI API. Point any SDK, editor, or agent at the URL below with a key. Keys are stored as
            Argon2id hashes in your MeowAI home — the raw token is shown once.
          </p>
        </div>
        <div className="actions">
          <button className="btn ghost sm" onClick={() => refresh()} disabled={loading}>
            Refresh
          </button>
        </div>
      </div>

      <section className="section">
        <div className="grid cards">
          <div className="card">
            <div className="card-title">
              <Icon name="globe" size={16} /> OpenAI-compatible base URL
            </div>
            <div className="codeblock" style={{ marginTop: 10 }}>
              <button className="btn ghost sm copy" onClick={async () => ctx.toast((await copyText(base)) ? "Copied base URL" : "Could not copy", "ok")}>
                <Icon name="copy" size={13} />
              </button>
              {base}
            </div>
            <div className="small muted" style={{ marginTop: 10 }}>
              Loopback only by default. LAN clients can connect if you start the daemon with a different <span className="mono">MEOWAI_BIND</span>.
            </div>
          </div>
          <div className="card">
            <div className="card-title">
              <Icon name="shield" size={16} /> How auth works
            </div>
            <ul className="small muted" style={{ margin: "10px 0 0", paddingLeft: 18, lineHeight: 1.8 }}>
              <li>Send <span className="mono">Authorization: Bearer &lt;key&gt;</span> or <span className="mono">x-api-key: &lt;key&gt;</span>.</li>
              <li>Each key carries scopes — least privilege is enforced per endpoint.</li>
              <li>Revoking a key takes effect immediately for every client.</li>
              <li>This desktop UI uses an auto-generated loopback admin key from <span className="mono">run/local-api-key</span>.</li>
            </ul>
          </div>
          <div className="card">
            <div className="card-title">
              <Icon name="shield" size={16} /> Root folder
            </div>
            <div className="small mono" style={{ marginTop: 10, wordBreak: "break-all" }}>{ctx.overview?.home ?? root}</div>
            <div className="small muted" style={{ marginTop: 10 }}>
              Models, partial downloads, cache, database and logs all stay inside this single root — uninstalling is deleting this folder.
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <SectionTitle title="Connect a client" sub="Copy a working snippet. Replace the key placeholder with one you create below." />
        <div className="grid cards">
          <div className="card">
            <div className="card-title">cURL</div>
            <div className="codeblock" style={{ marginTop: 10 }}>
              <button className="btn ghost sm copy" onClick={async () => ctx.toast((await copyText(curlSnippet)) ? "Copied snippet" : "Could not copy", "ok")}>
                <Icon name="copy" size={13} />
              </button>
              <code>{curlSnippet}</code>
            </div>
          </div>
          <div className="card">
            <div className="card-title">OpenAI Python SDK</div>
            <div className="codeblock" style={{ marginTop: 10 }}>
              <button className="btn ghost sm copy" onClick={async () => ctx.toast((await copyText(pythonSnippet)) ? "Copied snippet" : "Could not copy", "ok")}>
                <Icon name="copy" size={13} />
              </button>
              <code>{pythonSnippet}</code>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <SectionTitle
          title="Create a key"
          sub="Name it after the app that will use it, then pick the smallest set of scopes that does the job."
        />
        {created ? (
          <div className="key-reveal">
            <div className="row between" style={{ gap: 10, marginBottom: 8 }}>
              <b className="row" style={{ gap: 6 }}>
                <Icon name="check" size={15} /> Key created — copy it now
              </b>
              <button className="btn ghost sm" onClick={() => setCreated(null)}>Dismiss</button>
            </div>
            <div className="codeblock" style={{ whiteSpace: "pre-wrap", wordBreak: "break-all" }}>
              <button
                className="btn ghost sm copy"
                onClick={async () => ctx.toast((await copyText(created.key)) ? "Key copied" : "Could not copy", "ok")}
              >
                <Icon name="copy" size={13} />
              </button>
              <code>{created.key}</code>
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>
              {created.notice || "This is the only time the full key is shown. It is stored hashed on disk."}
            </div>
          </div>
        ) : null}

        <div className="card">
          <div className="row" style={{ gap: 10, flexWrap: "wrap", alignItems: "flex-end" }}>
            <label className="field grow" style={{ minWidth: 220 }}>
              <span className="small muted">Name</span>
              <input
                className="input"
                placeholder="e.g. Cursor, OpenCode, my-agent"
                value={name}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void create()}
                maxLength={64}
              />
            </label>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              {QUICK.map((q) => (
                <button
                  key={q.label}
                  className={cx("btn sm", selected.length === q.scopes.length && q.scopes.every((s) => selected.includes(s)) ? "primary" : "ghost")}
                  onClick={() => setSelected(q.scopes)}
                  type="button"
                >
                  {q.label}
                </button>
              ))}
            </div>
          </div>
          <div style={{ marginTop: 12 }}>
            <div className="small muted" style={{ marginBottom: 6 }}>Scopes</div>
            <div style={{ display: "grid", gap: 2 }}>
              {scopes.map((s) => {
                const on = selected.includes(s);
                return (
                  <label key={s} className="check-row" style={{ cursor: "pointer", alignItems: "center" }}>
                    <input
                      type="checkbox"
                      checked={on}
                      onChange={() => setSelected((prev) => (prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]))}
                      style={{ accentColor: "var(--accent)" }}
                    />
                    <span className="grow">
                      <span className="mono small">{s}</span>
                      <span className="small muted" style={{ marginLeft: 8 }}>{SCOPE_HELP[s] ?? "Scoped access"}</span>
                    </span>
                  </label>
                );
              })}
            </div>
          </div>
          <div className="row" style={{ marginTop: 14, gap: 8 }}>
            <button className="btn primary" onClick={() => void create()} disabled={busy || !name.trim()}>
              <Icon name="plus" size={15} /> {busy ? "Creating…" : "Create API key"}
            </button>
            <span className="tiny muted">The key is shown once and stored hashed.</span>
          </div>
        </div>
      </section>

      <section className="section">
        <SectionTitle title="Your keys" sub={`${active.length} active · ${revoked.length} revoked`} />
        {loading ? (
          <Skeleton h={140} />
        ) : keys.length === 0 ? (
          <Empty title="No API keys yet" hint="Create one above to connect an editor or agent to this daemon." />
        ) : (
          <div className="card">
            {keys.map((k) => (
              <div className="key-row" key={k.id}>
                <div className="grow" style={{ minWidth: 200 }}>
                  <div className="row" style={{ gap: 7, flexWrap: "wrap" }}>
                    <b>{k.name}</b>
                    <span className="pill mono">{k.prefix}…</span>
                    {k.revoked ? <StatusPill kind="bad">Revoked</StatusPill> : <StatusPill kind="ok">Active</StatusPill>}
                  </div>
                  <div className="row" style={{ gap: 5, flexWrap: "wrap", marginTop: 6 }}>
                    {k.scopes.map((s) => (
                      <span className="pill" key={s}>{s}</span>
                    ))}
                  </div>
                  <div className="tiny muted" style={{ marginTop: 6 }}>
                    Created {formatDate(k.createdAt)} · {k.lastUsedAt ? `last used ${timeAgo(k.lastUsedAt)}` : "never used"}
                  </div>
                </div>
                {!k.revoked ? (
                  confirmId === k.id ? (
                    <div className="row" style={{ gap: 6 }}>
                      <button className="btn danger sm" disabled={busy} onClick={() => void revoke(k)}>Confirm revoke</button>
                      <button className="btn ghost sm" onClick={() => setConfirmId(null)}>Cancel</button>
                    </div>
                  ) : (
                    <button className="btn ghost sm danger" onClick={() => setConfirmId(k.id)}>
                      <Icon name="trash" size={14} /> Revoke
                    </button>
                  )
                ) : null}
              </div>
            ))}
          </div>
        )}
      </section>

      {created ? (
        <Modal
          title="Save your new API key"
          onClose={() => setCreated(null)}
          footer={
            <>
              <button
                className="btn ghost"
                onClick={async () => {
                  const ok = await copyText(created.key);
                  ctx.toast(ok ? "Key copied" : "Could not copy", ok ? "ok" : "bad");
                }}
              >
                <Icon name="copy" size={14} /> Copy key
              </button>
              <button className="btn primary" onClick={() => setCreated(null)}>I saved it</button>
            </>
          }
        >
          <div className="small muted" style={{ marginBottom: 10 }}>
            This full key is shown once for <b>{created.record.name}</b>. Copy it into your client now — MeowAI only keeps its hash.
          </div>
          <div className="codeblock" style={{ whiteSpace: "pre-wrap", wordBreak: "break-all" }}>
            <button
              className="btn ghost sm copy"
              onClick={async () => ctx.toast((await copyText(created.key)) ? "Key copied" : "Could not copy", "ok")}
            >
              <Icon name="copy" size={13} />
            </button>
            <code>{created.key}</code>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 12 }}>
            {created.record.scopes.map((s) => (
              <span className="pill" key={s}>{s}</span>
            ))}
          </div>
          <div className="tiny muted" style={{ marginTop: 10 }}>{created.notice}</div>
        </Modal>
      ) : null}
    </>
  );
}
