import { useSyncExternalStore } from 'react';
import type { ChatMessage, ChatSession } from './types';
import { uid } from './lib';

/**
 * Durable chat store for the workspace.
 *
 * Chat state lives outside React so an in-flight stream keeps writing into the
 * right session even if the user opens the Model Hub or switches pages. State
 * is persisted to localStorage (debounced while tokens stream), and the
 * in-flight controller lets the composer show Stop in any mounted Chat page.
 */

const SESSIONS_KEY = 'meowai.sessions.v1';
const ACTIVE_KEY = 'meowai.activeSession';

export interface Inflight {
  sid: string;
  assistantId: string;
  abort: AbortController;
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((s): s is ChatSession => !!s && typeof s.id === 'string' && Array.isArray(s.messages))
      .map((s) => ({
        ...s,
        title: typeof s.title === 'string' && s.title.trim() ? s.title : 'New chat',
        // A previous page load may have been interrupted mid-stream.
        messages: s.messages.map((m) =>
          m && m.pending
            ? m.content || m.reasoning
              ? { ...m, pending: false, stopped: true }
              : null
            : m,
        ).filter((m): m is ChatMessage => !!m),
      }));
  } catch {
    return [];
  }
}

let sessions: ChatSession[] = loadSessions();
let activeId: string = (() => {
  const saved = localStorage.getItem(ACTIVE_KEY) ?? '';
  if (saved && sessions.some((s) => s.id === saved)) return saved;
  return sessions[0]?.id ?? '';
})();
let inflight: Inflight | null = null;
let version = 0;
let saveTimer: number | null = null;
const listeners = new Set<() => void>();

function emit(): void {
  version++;
  listeners.forEach((l) => l());
}

function persistNow(): void {
  if (saveTimer !== null) {
    window.clearTimeout(saveTimer);
    saveTimer = null;
  }
  try {
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
    if (activeId) localStorage.setItem(ACTIVE_KEY, activeId);
    else localStorage.removeItem(ACTIVE_KEY);
  } catch {
    /* localStorage full or unavailable — chats stay in memory for this session */
  }
}

function persistSoon(): void {
  if (saveTimer !== null) return;
  saveTimer = window.setTimeout(() => {
    saveTimer = null;
    persistNow();
  }, 450);
}

if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', persistNow);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') persistNow();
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
  emit();
  return true;
}

export function renameSession(id: string, title: string): void {
  const clean = title.replace(/\s+/g, ' ').trim().slice(0, 80);
  if (!clean) return;
  sessions = sessions.map((s) => (s.id === id ? { ...s, title: clean, updatedAt: Date.now() } : s));
  persistNow();
  emit();
}

export function patchSession(id: string, fn: (s: ChatSession) => ChatSession, persistNowFlag = true): void {
  sessions = sessions.map((s) => (s.id === id ? fn(s) : s));
  if (persistNowFlag) persistNow();
  else persistSoon();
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
  emit();
}

export function appendMessages(sid: string, msgs: ChatMessage[]): void {
  sessions = sessions.map((s) =>
    s.id === sid ? { ...s, messages: [...s.messages, ...msgs], updatedAt: Date.now() } : s,
  );
  persistNow();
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
  emit();
}
