import { useSyncExternalStore } from 'react';
import { api } from './api';
import type { ChatMessage, ChatSession, ContextSessionMeta } from './types';
import { uid } from './lib';

/**
 * Durable chat store for the workspace.
 *
 * Chat state lives outside React so an in-flight stream keeps writing into the
 * right session even if the user opens the Model Hub or switches pages.
 *
 * v0.8.0 "Context Streaming": chats are persisted in the MeowAI home
 * (`~/.meowai/context/sessions/<id>.json`) through the daemon, so the
 * conversation length is no longer capped by browser localStorage (~5 MB).
 * localStorage stays as a fast boot cache for small/medium chats; the daemon
 * copy is authoritative when a chat grows past it or when another browser
 * opens the workspace.
 */

const SESSIONS_KEY = 'meowai.sessions.v1';
const ACTIVE_KEY = 'meowai.activeSession';
/** Above this size the full session JSON is no longer kept in localStorage. */
const LOCAL_LIMIT = 3_500_000;

export interface Inflight {
  sid: string;
  assistantId: string;
  abort: AbortController;
}

function normalizeSession(s: unknown): ChatSession | null {
  if (!s || typeof s !== 'object') return null;
  const x = s as Partial<ChatSession>;
  if (typeof x.id !== 'string' || !Array.isArray(x.messages)) return null;
  return {
    ...(x as ChatSession),
    id: x.id,
    title: typeof x.title === 'string' && x.title.trim() ? x.title : 'New chat',
    createdAt: typeof x.createdAt === 'number' ? x.createdAt : Date.now(),
    updatedAt: typeof x.updatedAt === 'number' ? x.updatedAt : Date.now(),
    // A previous page load may have been interrupted mid-stream.
    messages: (x.messages as ChatMessage[])
      .map((m) =>
        m && m.pending
          ? m.content || m.reasoning
            ? { ...m, pending: false, stopped: true }
            : null
          : m,
      )
      .filter((m): m is ChatMessage => !!m),
  };
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed.map(normalizeSession).filter((s): s is ChatSession => !!s);
  } catch {
    return [];
  }
}

let sessions: ChatSession[] = loadSessions();
let activeId: string = (() => {
  let saved = '';
  try {
    saved = localStorage.getItem(ACTIVE_KEY) ?? '';
  } catch {
    saved = '';
  }
  if (saved && sessions.some((s) => s.id === saved)) return saved;
  return sessions[0]?.id ?? '';
})();
let inflight: Inflight | null = null;
let version = 0;
let saveTimer: number | null = null;
const listeners = new Set<() => void>();

// ---- daemon persistence (context/sessions) ---------------------------------

const dirty = new Set<string>();
const deleted = new Set<string>();
let syncTimer: number | null = null;
let retryTimer: number | null = null;
let syncing = false;

function scheduleFlush(delay: number): void {
  if (typeof window === 'undefined' || syncTimer !== null) return;
  syncTimer = window.setTimeout(() => {
    syncTimer = null;
    void flushSync();
  }, delay);
}

function scheduleSync(id: string, removed = false): void {
  if (removed) {
    deleted.add(id);
    dirty.delete(id);
  } else {
    dirty.add(id);
  }
  scheduleFlush(800);
}

/** Push dirty/deleted sessions to the daemon. Safe to call repeatedly. */
export async function flushSync(): Promise<void> {
  if (typeof window === 'undefined') return;
  if (syncing) {
    scheduleFlush(600);
    return;
  }
  syncing = true;
  try {
    for (const id of [...deleted]) {
      try {
        await api.contextDelete(id);
        deleted.delete(id);
      } catch {
        /* daemon unreachable — retried below */
      }
    }
    for (const id of [...dirty]) {
      const s = sessions.find((x) => x.id === id);
      if (!s) {
        dirty.delete(id);
        continue;
      }
      // Delete before awaiting so mutations made during the PUT re-mark it dirty.
      dirty.delete(id);
      try {
        await api.contextPut(id, s);
      } catch {
        dirty.add(id);
      }
    }
  } finally {
    syncing = false;
    if ((dirty.size || deleted.size) && retryTimer === null) {
      retryTimer = window.setTimeout(() => {
        retryTimer = null;
        void flushSync();
      }, 5000);
    }
  }
}

/**
 * Two-way sync with the daemon's on-disk session store on app start:
 * newer local sessions are pushed, newer/missing-in-local sessions are pulled.
 */
export async function hydrateFromDaemon(): Promise<{ loaded: number; pushed: number }> {
  let metas: ContextSessionMeta[] = [];
  try {
    const res = await api.contextSessions();
    metas = res.sessions ?? [];
  } catch {
    return { loaded: 0, pushed: 0 };
  }
  const disk = new Map(metas.map((m) => [m.id, m]));
  const local = new Map(sessions.map((s) => [s.id, s]));
  let loaded = 0;
  let pushed = 0;

  // Local → disk when missing or newer locally.
  for (const s of sessions) {
    const meta = disk.get(s.id);
    if (!meta || s.updatedAt > meta.updatedAt) {
      scheduleSync(s.id);
      pushed++;
    }
  }
  // Disk → local when missing or newer on disk.
  for (const meta of metas) {
    const cur = local.get(meta.id);
    if (cur && cur.updatedAt >= meta.updatedAt) continue;
    try {
      const res = await api.contextGet(meta.id);
      const incoming = normalizeSession(res.session);
      if (!incoming) continue;
      if (sessions.some((s) => s.id === incoming.id)) {
        sessions = sessions.map((s) => (s.id === incoming.id ? incoming : s));
      } else {
        sessions = [...sessions, incoming];
      }
      local.set(incoming.id, incoming);
      loaded++;
    } catch {
      /* skip unreadable session */
    }
  }
  if (loaded) {
    sessions = [...sessions].sort((a, b) => b.updatedAt - a.updatedAt);
    if (!activeId || !sessions.some((s) => s.id === activeId)) activeId = sessions[0]?.id ?? '';
    writeLocalCache();
    emit();
  }
  if (pushed) scheduleFlush(350);
  return { loaded, pushed };
}

function emit(): void {
  version++;
  listeners.forEach((l) => l());
}

function writeLocalCache(): void {
  try {
    const serialized = JSON.stringify(sessions);
    if (serialized.length <= LOCAL_LIMIT) {
      localStorage.setItem(SESSIONS_KEY, serialized);
    } else {
      // Too big for localStorage — keep only the active chat as a small cache.
      // The daemon copy under ~/.meowai/context/sessions holds everything.
      const active = sessions.find((s) => s.id === activeId) ?? sessions[0];
      if (active) {
        const small = JSON.stringify([active]);
        if (small.length <= LOCAL_LIMIT) localStorage.setItem(SESSIONS_KEY, small);
        else localStorage.removeItem(SESSIONS_KEY);
      } else {
        localStorage.removeItem(SESSIONS_KEY);
      }
    }
    if (activeId) localStorage.setItem(ACTIVE_KEY, activeId);
    else localStorage.removeItem(ACTIVE_KEY);
  } catch {
    /* quota / unavailable — the daemon copy is authoritative */
  }
}

function persistNow(): void {
  if (saveTimer !== null) {
    window.clearTimeout(saveTimer);
    saveTimer = null;
  }
  writeLocalCache();
}

function persistSoon(): void {
  if (saveTimer !== null) return;
  saveTimer = window.setTimeout(() => {
    saveTimer = null;
    persistNow();
  }, 450);
}

if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', () => {
    persistNow();
    void flushSync();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      persistNow();
      void flushSync();
    }
  });
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

function getVersion(): number {
  return version;
}

export function useChatStore(): { sessions: ChatSession[]; activeId: string; inflight: Inflight | null } {
  useSyncExternalStore(subscribe, getVersion, getVersion);
  return { sessions, activeId, inflight };
}

export function getInflight(): Inflight | null {
  return inflight;
}

export function setInflight(next: Inflight | null): void {
  inflight = next;
  emit();
}

export function createSession(title?: string): ChatSession {
  const now = Date.now();
  const session: ChatSession = {
    id: uid('chat'),
    title: title?.trim() ? title.trim().slice(0, 80) : 'New chat',
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
  sessions = [session, ...sessions];
  activeId = session.id;
  persistNow();
  scheduleSync(session.id);
  emit();
  return session;
}

export function setActiveSession(id: string): void {
  if (activeId === id) return;
  activeId = id;
  persistNow();
  emit();
}

export function deleteSession(id: string): boolean {
  if (inflight?.sid === id) return false;
  sessions = sessions.filter((s) => s.id !== id);
  if (activeId === id) activeId = sessions[0]?.id ?? '';
  persistNow();
  scheduleSync(id, true);
  emit();
  return true;
}

export function renameSession(id: string, title: string): void {
  const clean = title.replace(/\s+/g, ' ').trim().slice(0, 80);
  if (!clean) return;
  sessions = sessions.map((s) => (s.id === id ? { ...s, title: clean, updatedAt: Date.now() } : s));
  persistNow();
  scheduleSync(id);
  emit();
}

export function patchSession(id: string, fn: (s: ChatSession) => ChatSession, persistNowFlag = true): void {
  sessions = sessions.map((s) => (s.id === id ? fn(s) : s));
  if (persistNowFlag) persistNow();
  else persistSoon();
  scheduleSync(id);
  emit();
}

export function patchMessage(
  sid: string,
  mid: string,
  fn: (m: ChatMessage) => ChatMessage,
  opts: { persist?: boolean } = {},
): void {
  sessions = sessions.map((s) =>
    s.id === sid
      ? { ...s, updatedAt: Date.now(), messages: s.messages.map((m) => (m.id === mid ? fn(m) : m)) }
      : s,
  );
  if (opts.persist === false) persistSoon();
  else persistNow();
  scheduleSync(sid);
  emit();
}

/** Persist a Graph Memory snapshot for a chat; records `graphPersisted` on the session. */
export function persistGraph(sid: string, snapshot: Record<string, unknown>): void {
  const builtAt = typeof snapshot.builtAt === 'number' ? snapshot.builtAt : Date.now();
  api.contextGraph(sid, snapshot).catch(() => undefined);
  sessions = sessions.map((s) => (s.id === sid && s.graphPersisted !== builtAt ? { ...s, graphPersisted: builtAt } : s));
  persistNow();
  scheduleSync(sid);
  emit();
}

export function appendMessages(sid: string, msgs: ChatMessage[]): void {
  sessions = sessions.map((s) =>
    s.id === sid ? { ...s, messages: [...s.messages, ...msgs], updatedAt: Date.now() } : s,
  );
  persistNow();
  scheduleSync(sid);
  emit();
}

/** Removes a message and everything after it (used before regenerating). */
export function dropFromMessage(sid: string, mid: string): void {
  sessions = sessions.map((s) => {
    if (s.id !== sid) return s;
    const idx = s.messages.findIndex((m) => m.id === mid);
    if (idx < 0) return s;
    return { ...s, messages: s.messages.slice(0, idx), updatedAt: Date.now() };
  });
  persistNow();
  scheduleSync(sid);
  emit();
}
