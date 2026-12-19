import { useSyncExternalStore } from 'react';

/**
 * Live generation telemetry shared by the Chat page and the Pulse panel.
 * Kept in a tiny module store so it survives page switches and re-renders
 * without threading props through the whole app.
 */
export interface LiveState {
  pending: boolean;
  /** Human readable phase, e.g. "Loading model…", "Thinking…", "Generating…". */
  phase: string;
  /** Epoch ms when the current turn started. */
  startedAt: number;
  modelId: string;
  /** Characters streamed so far (content + reasoning), used for a live token estimate. */
  textLen: number;
}

let state: LiveState = { pending: false, phase: '', startedAt: 0, modelId: '', textLen: 0 };
const listeners = new Set<() => void>();

export function setLive(patch: Partial<LiveState>): void {
  state = { ...state, ...patch };
  listeners.forEach((l) => l());
}

export function getLive(): LiveState {
  return state;
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

export function useLive(): LiveState {
  return useSyncExternalStore(subscribe, getLive, getLive);
}
