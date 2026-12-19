import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, streamChat } from "../api";
import type { AppCtx } from "../App";
import { CatLogo, Icon } from "../components/Icons";
import { Markdown } from "../components/Markdown";
import type { ChatMessage, ChatSession, ModelGroupView } from "../types";
import { copyText, cx, formatBytes, formatDuration, uid } from "../lib";

const SESSIONS_KEY = "meowai.sessions.v1";
const ACTIVE_KEY = "meowai.activeSession";
const MODEL_KEY = "meowai.selectedModel";

const STARTERS = [
  { label: "Explain a hard idea simply", prompt: "Explain how sparse mixture-of-experts models can run on a laptop with limited memory, in plain language." },
  { label: "Write some code", prompt: "Write a small, production-quality Python function that retries an HTTP request with exponential backoff and jitter. Include brief notes." },
  { label: "Plan a project", prompt: "Help me plan a focused one-week project to learn local LLM inference. Give a practical day-by-day outline." },
  { label: "Think it through", prompt: "A café sells two drinks: a large one costs $4.20 and a small one costs $2.80. In one morning it sells 73 drinks for $252.00. How many of each did it sell? Show your reasoning." },
];

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (s): s is ChatSession => s && typeof s.id === "string" && Array.isArray(s.messages),
    );
  } catch {
    return [];
  }
}

function newSession(): ChatSession {
  const now = Date.now();
  return { id: uid("chat"), title: "New chat", createdAt: now, updatedAt: now, messages: [] };
}

function wireMessages(messages: ChatMessage[]): ChatMessage[] {
  return messages.filter((m) => !m.error && !m.pending && (m.role === "user" || m.role === "assistant") && m.content.trim());
}

export default function ChatPage({ ctx }: { ctx: AppCtx }) {
  const [sessions, setSessions] = useState<ChatSession[]>(loadSessions);
  const [activeId, setActiveId] = useState<string>(() => localStorage.getItem(ACTIVE_KEY) ?? "");
  const [models, setModels] = useState<ModelGroupView[]>([]);
  const [modelId, setModelId] = useState<string>(() => localStorage.getItem(MODEL_KEY) ?? "");
  const [modelMenu, setModelMenu] = useState(false);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState("");
  const [elapsedMs, setElapsedMs] = useState(0);
  const [tokPerSec, setTokPerSec] = useState<number | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const startRef = useRef(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const active = useMemo(
    () => sessions.find((s) => s.id === activeId) ?? sessions[0],
    [sessions, activeId],
  );
  const readyModels = useMemo(() => models.filter((m) => m.ready), [models]);
  const selected = useMemo(() => models.find((m) => m.groupId === modelId), [models, modelId]);
  const liveLoaded = ctx.overview?.loaded?.groupId;

  const loadModels = useCallback(async () => {
    try {
      const res = await api.models();
      setModels(res.models);
      const loaded = ctx.overview?.loaded?.groupId;
      setModelId((prev) => {
        if (prev && res.models.some((m) => m.groupId === prev && m.ready)) return prev;
        if (loaded && res.models.some((m) => m.groupId === loaded && m.ready)) return loaded;
        const first = res.models.find((m) => m.ready);
        return first?.groupId ?? prev;
      });
    } catch {
      /* transient; overview poll will keep the app alive */
    }
  }, [ctx.overview?.loaded?.groupId]);

  useEffect(() => {
    void loadModels();
    const t = window.setInterval(() => void loadModels(), 6000);
    return () => window.clearInterval(t);
  }, [loadModels]);

  useEffect(() => {
    // Follow a model loaded from another view if nothing was selected yet.
    if (liveLoaded && !models.some((m) => m.groupId === modelId && m.ready)) {
      setModelId(liveLoaded);
    }
  }, [liveLoaded, modelId, models]);

  useEffect(() => {
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
  }, [sessions]);

  useEffect(() => {
    if (active) localStorage.setItem(ACTIVE_KEY, active.id);
    else localStorage.removeItem(ACTIVE_KEY);
  }, [active]);

  useEffect(() => {
    if (modelId) localStorage.setItem(MODEL_KEY, modelId);
  }, [modelId]);

  useEffect(() => {
    if (!busy) return;
    const t = window.setInterval(() => setElapsedMs(Date.now() - startRef.current), 150);
    return () => window.clearInterval(t);
  }, [busy]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [active?.messages, active?.id, input, phase]);

  useEffect(() => {
    if (!modelMenu) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setModelMenu(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [modelMenu]);

  const startNewChat = () => {
    if (busy) return;
    const fresh = newSession();
    setSessions((prev) => [fresh, ...prev]);
    setActiveId(fresh.id);
    setNotice(null);
    setTokPerSec(null);
    setElapsedMs(0);
    setInput("");
    window.setTimeout(() => taRef.current?.focus(), 30);
  };

  const removeSession = (id: string) => {
    if (busy && active?.id === id) return;
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (activeId === id) setActiveId(next[0]?.id ?? "");
      return next;
    });
  };

  const stop = () => {
    abortRef.current?.abort();
  };

  const send = async (preset?: string) => {
    if (busy) return;
    const text = (preset ?? input).trim();
    if (!text) return;
    if (!modelId || !selected) {
      ctx.toast("Pick a ready model first — opening the Model Hub.", "info");
      ctx.openModel();
      return;
    }
    if (!selected.ready) {
      ctx.toast("That model is not downloaded yet.", "bad");
      ctx.openModel(selected.groupId);
      return;
    }

    const now = Date.now();
    let session = active;
    if (!session) {
      session = newSession();
      setSessions((prev) => [session as ChatSession, ...prev]);
      setActiveId(session.id);
    }
    const sid = session.id;
    const history = wireMessages(session.messages);
    const userMsg: ChatMessage = { id: uid("m"), role: "user", content: text, createdAt: now };
    const assistantId = uid("m");
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      pending: true,
      model: selected.name,
      createdAt: now + 1,
    };

    setSessions((prev) => {
      const exists = prev.some((s) => s.id === sid);
      if (!exists) {
        return [
          { ...session!, title: text.slice(0, 48), messages: [userMsg, assistantMsg], updatedAt: now },
          ...prev,
        ];
      }
      return prev.map((s) =>
        s.id === sid
          ? {
              ...s,
              title: s.messages.length === 0 ? text.slice(0, 48) : s.title,
              messages: [...s.messages, userMsg, assistantMsg],
              updatedAt: now,
            }
          : s,
      );
    });
    setInput("");
    if (taRef.current) taRef.current.style.height = "auto";
    setNotice(null);
    setBusy(true);
    setPhase("Preparing…");
    setTokPerSec(null);
    setElapsedMs(0);
    startRef.current = Date.now();

    const controller = new AbortController();
    abortRef.current = controller;
    let usage: { promptTokens?: number; completionTokens?: number } = {};

    const patchAssistant = (fn: (m: ChatMessage) => ChatMessage) => {
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sid
            ? { ...s, updatedAt: Date.now(), messages: s.messages.map((m) => (m.id === assistantId ? fn(m) : m)) }
            : s,
        ),
      );
    };

    try {
      if (ctx.overview?.loaded?.groupId !== modelId) {
        setPhase("Loading model into memory…");
        await api.load(modelId);
        void ctx.refresh();
        void loadModels();
      }
      if (controller.signal.aborted) throw new DOMException("Aborted", "AbortError");
      setPhase("Generating…");
      await streamChat(modelId, [...history, userMsg], controller.signal, {
        onDelta: (delta) =>
          patchAssistant((m) => ({ ...m, content: m.content + delta, pending: true })),
        onReasoning: (delta) =>
          patchAssistant((m) => ({ ...m, reasoning: (m.reasoning ?? "") + delta, pending: true })),
        onToolCall: (name, args) =>
          patchAssistant((m) => {
            const calls = [...(m.toolCalls ?? [])];
            const last = calls[calls.length - 1];
            if (last && last.name === name && name) last.arguments += args;
            else calls.push({ name: name || "tool", arguments: args });
            return { ...m, toolCalls: calls, pending: true };
          }),
        onUsage: (u) => {
          usage = u;
          patchAssistant((m) => ({ ...m, stats: { ...m.stats, ...u } }));
        },
        onDone: () => undefined,
      });
      const durationMs = Date.now() - startRef.current;
      const completion = usage.completionTokens;
      const speed = completion && durationMs > 0 ? completion / (durationMs / 1000) : null;
      setTokPerSec(speed);
      patchAssistant((m) => ({
        ...m,
        pending: false,
        stats: {
          promptTokens: usage.promptTokens ?? m.stats?.promptTokens,
          completionTokens: completion ?? m.stats?.completionTokens,
          durationMs,
          tokPerSec: speed ?? undefined,
        },
      }));
      const chars = (active?.messages ?? []).length;
      void chars;
    } catch (err) {
      const aborted = controller.signal.aborted || (err instanceof DOMException && err.name === "AbortError");
      if (aborted) {
        patchAssistant((m) => ({
          ...m,
          pending: false,
          content: m.content || "_Stopped before any output._",
          stats: { ...m.stats, durationMs: Date.now() - startRef.current },
        }));
      } else {
        const msg = err instanceof ApiError ? err.message : err instanceof Error ? err.message : String(err);
        patchAssistant((m) => ({
          ...m,
          pending: false,
          error: msg,
          content: m.content || "_The model did not produce a reply._",
          stats: { ...m.stats, durationMs: Date.now() - startRef.current },
        }));
        ctx.toast(msg, "bad");
      }
    } finally {
      abortRef.current = null;
      setBusy(false);
      setPhase("");
      void ctx.refresh();
    }
  };

  const autoGrow = () => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 190)}px`;
  };

  const livePct = Math.min(100, (elapsedMs / 30000) * 100);
  void livePct;

  return (
    <div className="chat-layout">
      <aside className="session-rail">
        <button className="btn primary sm" onClick={startNewChat} disabled={busy} style={{ marginBottom: 10 }}>
          <Icon name="plus" size={14} /> New chat
        </button>
        <div className="session-list">
          {sessions.length === 0 ? (
            <div className="small muted" style={{ padding: "10px 8px" }}>
              No conversations yet. Start one on the right.
            </div>
          ) : (
            [...sessions]
              .sort((a, b) => b.updatedAt - a.updatedAt)
              .map((s) => (
                <div
                  key={s.id}
                  className={cx("session-item", active?.id === s.id && "active")}
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    if (busy) return;
                    setActiveId(s.id);
                    setNotice(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !busy) setActiveId(s.id);
                  }}
                >
                  <Icon name="chat" size={14} />
                  <span className="title">{s.title || "New chat"}</span>
                  <button
                    className="del"
                    title="Delete conversation"
                    aria-label="Delete conversation"
                    onClick={(e) => {
                      e.stopPropagation();
                      removeSession(s.id);
                    }}
                  >
                    <Icon name="trash" size={13} />
                  </button>
                </div>
              ))
          )}
        </div>
        <div className="tiny muted" style={{ paddingTop: 8, borderTop: "1px solid var(--border)" }}>
          Chats stay in this browser only.
        </div>
      </aside>

      <div className="thread-wrap">
        <div className="chat-modelbar" ref={menuRef} style={{ position: "relative" }}>
          <button
            className="model-chip"
            onClick={() => setModelMenu((v) => !v)}
            title="Switch model"
            aria-haspopup="listbox"
            aria-expanded={modelMenu}
          >
            <span className={cx("dot", liveLoaded === modelId && "live")} />
            <span className="ellipsis" style={{ maxWidth: 280 }}>
              {selected?.name ?? "Choose a model"}
            </span>
            <Icon name="chevron" size={14} />
          </button>
          {selected ? (
            <span className="pill">{selected.quant ?? "GGUF"}</span>
          ) : null}
          {selected && liveLoaded !== selected.groupId ? (
            <span className="pill outline" title="Will be loaded automatically when you send">
              loads on send
            </span>
          ) : null}
          {liveLoaded === selected?.groupId && selected ? <span className="pill ok">live</span> : null}
          {busy ? (
            <span className="pill warn">
              <Icon name="pulse" size={12} /> {phase} {elapsedMs > 500 ? `· ${formatDuration(elapsedMs / 1000)}` : ""}
            </span>
          ) : null}
          <span className="grow" />
          {tokPerSec ? <span className="pill accent">{tokPerSec.toFixed(1)} tok/s</span> : null}
          <button className="btn ghost sm" onClick={() => ctx.openModel()} title="Open Model Hub">
            <Icon name="models" size={14} /> <span className="hide-sm">Model Hub</span>
          </button>

          {modelMenu ? (
            <div
              className="popover"
              style={{ top: 44, left: 18, width: 360, maxHeight: 380, overflow: "auto" }}
              role="listbox"
            >
              <div className="row between" style={{ marginBottom: 8 }}>
                <b className="small">Ready models</b>
                <button className="btn ghost sm" onClick={() => { setModelMenu(false); ctx.openModel(); }}>
                  Manage
                </button>
              </div>
              {readyModels.length === 0 ? (
                <div className="small muted" style={{ padding: "8px 2px" }}>
                  Nothing downloaded yet. Open the Model Hub to add one.
                </div>
              ) : (
                readyModels.map((m) => (
                  <button
                    key={m.groupId}
                    className={cx("theme-opt", m.groupId === modelId && "active")}
                    style={{ justifyContent: "space-between", padding: "8px 9px", marginBottom: 2 }}
                    onClick={() => {
                      setModelId(m.groupId);
                      localStorage.setItem(MODEL_KEY, m.groupId);
                      setModelMenu(false);
                    }}
                    title={m.name}
                    role="option"
                    aria-selected={m.groupId === modelId}
                  >
                    <span className="row" style={{ gap: 7, minWidth: 0 }}>
                      <span className={cx("dot-status", liveLoaded === m.groupId ? "ready" : "")} />
                      <span className="ellipsis" style={{ maxWidth: 215 }}>{m.name}</span>
                    </span>
                    <span className="tiny muted">{m.quant ?? formatBytes(m.totalBytes)}</span>
                  </button>
                ))
              )}
              {models.length > readyModels.length ? (
                <div className="tiny muted" style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
                  {models.length - readyModels.length} more in progress or incomplete in the Model Hub.
                </div>
              ) : null}
            </div>
          ) : null}
        </div>

        <div className="messages" ref={scrollRef}>
          {!active || active.messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-logo">
                <CatLogo size={50} />
              </div>
              <h2>What can I help you run?</h2>
              <p>
                {selected
                  ? `${selected.name} is selected. Send a message and MeowAI will fit it to this machine automatically.`
                  : "Choose a downloaded model, or add one from the Model Hub. Everything runs locally and your prompts never leave your network."}
              </p>
              {readyModels.length === 0 ? (
                <div style={{ marginBottom: 16 }}>
                  <button className="btn primary" onClick={() => ctx.openModel()}>
                    <Icon name="models" size={15} /> Find a model for this machine
                  </button>
                </div>
              ) : null}
              {notice ? <div className="pill warn" style={{ marginBottom: 12 }}>{notice}</div> : null}
              <div className="starters">
                {STARTERS.map((s) => (
                  <button
                    key={s.label}
                    className="starter"
                    onClick={() => {
                      if (!selected) {
                        ctx.openModel();
                        return;
                      }
                      setInput(s.prompt);
                      window.setTimeout(() => taRef.current?.focus(), 20);
                    }}
                  >
                    <b style={{ display: "block", color: "var(--text)", marginBottom: 3 }}>{s.label}</b>
                    <span className="small muted" style={{ display: "block" }}>
                      {s.prompt.length > 78 ? `${s.prompt.slice(0, 78)}…` : s.prompt}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages-inner">
              {active.messages.map((m) =>
                m.role === "user" ? (
                  <div className="msg user" key={m.id}>
                    <div className="bubble">{m.content}</div>
                  </div>
                ) : (
                  <div className="msg assistant" key={m.id}>
                    <div className="avatar">
                      <CatLogo size={20} />
                    </div>
                    <div className="bubble">
                      <div className="msg-meta">
                        <b>MeowAI</b>
                        {m.model ? <span>{m.model}</span> : null}
                        {m.stats?.promptTokens ? <span>{m.stats.promptTokens} in</span> : null}
                        {m.stats?.completionTokens ? <span>{m.stats.completionTokens} out</span> : null}
                        {m.stats?.tokPerSec ? <span>{m.stats.tokPerSec.toFixed(1)} tok/s</span> : null}
                        {m.pending ? <span className="pill accent">streaming</span> : null}
                      </div>

                      {m.reasoning ? (
                        <details className="reasoning" open={m.pending}>
                          <summary>
                            <Icon name="spark" size={13} /> Reasoning
                          </summary>
                          <div className="reason-body">{m.reasoning}</div>
                        </details>
                      ) : null}

                      {m.toolCalls?.length ? (
                        <div className="reasoning" style={{ padding: 10 }}>
                          {m.toolCalls.map((c, i) => (
                            <div key={i} className="small" style={{ marginBottom: i === m.toolCalls!.length - 1 ? 0 : 8 }}>
                              <b className="mono">{c.name}</b>
                              <pre className="codeblock" style={{ margin: "5px 0 0", whiteSpace: "pre-wrap" }}>{c.arguments || "{}"}</pre>
                            </div>
                          ))}
                        </div>
                      ) : null}

                      {m.content ? (
                        <div className="md">
                          <Markdown text={m.content} />
                          {m.pending ? <span className="cursor-blink" /> : null}
                        </div>
                      ) : m.pending ? (
                        <div className="typing" aria-label="Generating">
                          <span /><span /><span />
                        </div>
                      ) : null}

                      {m.error ? (
                        <div className="pill bad" style={{ marginTop: 8, whiteSpace: "normal" }}>
                          <Icon name="alert" size={13} /> {m.error}
                        </div>
                      ) : null}

                      <div className="msg-actions">
                        <button
                          className="btn ghost sm"
                          title="Copy reply"
                          onClick={async () => {
                            const ok = await copyText(m.content);
                            ctx.toast(ok ? "Copied to clipboard" : "Could not copy", ok ? "ok" : "bad");
                          }}
                        >
                          <Icon name="copy" size={13} /> Copy
                        </button>
                        {m.stats?.durationMs ? (
                          <span className="tiny muted" style={{ padding: "5px 6px" }}>
                            {formatDuration(m.stats.durationMs / 1000)}
                          </span>
                        ) : null}
                      </div>
                    </div>
                  </div>
                ),
              )}
            </div>
          )}
        </div>

        <div className="composer-wrap">
          {liveLoaded && selected && liveLoaded !== selected.groupId ? (
            <div className="small muted" style={{ maxWidth: 820, margin: "0 auto 6px", paddingLeft: 4 }}>
              <Icon name="alert" size={13} /> {ctx.overview?.loaded?.displayName} is currently loaded. Sending will swap in {selected.name}.
            </div>
          ) : null}
          <div className="composer">
            <textarea
              ref={taRef}
              rows={1}
              placeholder={
                selected ? `Message ${selected.name}…` : "Choose a model to start chatting…"
              }
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                autoGrow();
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void send();
                }
              }}
              aria-label="Message"
              disabled={false}
            />
            <div className="composer-foot">
              <span className="composer-hint hide-sm">
                Enter to send · Shift+Enter for a new line
              </span>
              <span className="grow" />
              {!selected && readyModels.length > 0 ? (
                <span className="tiny muted">No model selected</span>
              ) : null}
              {busy ? (
                <button className="send-btn stop" onClick={stop} title="Stop generating" aria-label="Stop generating">
                  <Icon name="stop" size={15} />
                </button>
              ) : (
                <button
                  className="send-btn"
                  onClick={() => void send()}
                  disabled={!input.trim()}
                  title="Send message"
                  aria-label="Send message"
                >
                  <Icon name="send" size={15} />
                </button>
              )}
            </div>
          </div>
          <div className="tiny muted" style={{ maxWidth: 820, margin: "6px auto 0", textAlign: "center" }}>
            Local inference can make mistakes. Check important answers. Nothing leaves this machine unless you expose the daemon.
          </div>
        </div>
      </div>
    </div>
  );
}
