import type {
  Artifact, Bootstrap, ChatMessage, DoctorReport, Extension, HubModelDetail, HubPreset,
  HubSearchItem, Inventory, ModelGroupView, Overview, PublicKey, Settings,
} from './types';

const KEY_STORAGE = 'meowai.apiKey';
const BASE_STORAGE = 'meowai.apiBase';

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function apiBase(): string {
  const saved = localStorage.getItem(BASE_STORAGE);
  if (saved) return saved.replace(/\/+$/, '');
  // Tauri production builds are served from a custom scheme and talk to the
  // local daemon directly. Web builds use same-origin (proxied by Vite in dev).
  if (location.protocol === 'tauri:' || location.hostname === 'tauri.localhost') {
    return 'http://127.0.0.1:18787';
  }
  return '';
}

export function setApiBase(url: string) {
  const clean = url.trim().replace(/\/+$/, '');
  if (clean) localStorage.setItem(BASE_STORAGE, clean);
  else localStorage.removeItem(BASE_STORAGE);
}

export function getKey(): string | null {
  return localStorage.getItem(KEY_STORAGE);
}

export function setKey(token: string | null) {
  if (token) localStorage.setItem(KEY_STORAGE, token);
  else localStorage.removeItem(KEY_STORAGE);
}

/** Fetch the loopback bootstrap key. Only works from the same machine. */
export async function bootstrapLocal(): Promise<Bootstrap> {
  const res = await fetch(`${apiBase()}/api/bootstrap`);
  if (!res.ok) throw new ApiError(res.status, await extractError(res));
  return (await res.json()) as Bootstrap;
}

export async function connectLocal(): Promise<Bootstrap> {
  const boot = await bootstrapLocal();
  setKey(boot.apiKey);
  return boot;
}

async function extractError(res: Response): Promise<string> {
  const text = await res.text().catch(() => '');
  try {
    const data = JSON.parse(text) as { message?: string; error?: { message?: string } | string };
    if (typeof data.message === 'string') return data.message;
    if (typeof data.error === 'string') return data.error;
    if (data.error && typeof data.error === 'object' && data.error.message) return data.error.message;
  } catch {
    /* not JSON */
  }
  return text.slice(0, 300) || `${res.status} ${res.statusText}`;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getKey();
  const headers = new Headers(init.headers);
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  const res = await fetch(`${apiBase()}${path}`, { ...init, headers });
  if (!res.ok) throw new ApiError(res.status, await extractError(res));
  return (await res.json()) as T;
}

export const api = {
  health: () => request<{ status: string; version: string; name: string; llamaVersion?: string }>('/health'),
  overview: () => request<Overview>('/api/overview'),
  settings: () => request<Settings>('/api/settings'),
  doctor: () => request<DoctorReport>('/api/doctor'),
  inventory: () => request<Inventory>('/api/inventory'),
  repair: () => request<{ reconciled: unknown; removedOrphanPartials: number; resume: unknown[] }>('/api/repair', { method: 'POST' }),

  presets: () => request<HubPreset[]>('/api/hub/presets'),
  hubSearch: (q: string, limit = 24, uncensoredOnly = false) =>
    request<{ items: HubSearchItem[]; query: string }>(
      `/api/hub/search?q=${encodeURIComponent(q)}&limit=${limit}${uncensoredOnly ? '&uncensoredOnly=true' : ''}`,
    ),
  hubModel: (repoId: string, refresh = false) =>
    request<HubModelDetail>(`/api/hub/model?repoId=${encodeURIComponent(repoId)}${refresh ? '&refresh=1' : ''}`),
  download: (repoId: string, variantKey: string) =>
    request<{ groupId: string; started: boolean }>('/api/hub/download', {
      method: 'POST',
      body: JSON.stringify({ repoId, variantKey }),
    }),
  cancelDownload: (groupId: string) =>
    request<{ cancelled: boolean }>('/api/hub/cancel', { method: 'POST', body: JSON.stringify({ groupId }) }),

  models: () => request<{ models: ModelGroupView[] }>('/api/models'),
  load: (groupId: string, contextSize?: number) =>
    request<{ loaded: unknown }>('/api/models/load', {
      method: 'POST',
      body: JSON.stringify(contextSize ? { groupId, contextSize } : { groupId }),
    }),
  unload: () => request<{ loaded: null }>('/api/models/unload', { method: 'POST' }),
  deleteModel: (groupId: string) =>
    request<{ removed: unknown }>('/api/models/delete', { method: 'POST', body: JSON.stringify({ groupId }) }),
  resumeModel: (groupId?: string) =>
    request<{ started: string[] }>('/api/models/resume', { method: 'POST', body: JSON.stringify(groupId ? { groupId } : {}) }),

  keys: () => request<{ keys: PublicKey[]; availableScopes: string[] }>('/api/keys'),
  createKey: (name: string, scopes: string[]) =>
    request<{ key: string; record: PublicKey; notice: string }>('/api/keys', {
      method: 'POST',
      body: JSON.stringify({ name, scopes }),
    }),
  revokeKey: (id: string) => request<{ revoked: boolean }>(`/api/keys/${id}`, { method: 'DELETE' }),

  extensions: () => request<{ extensions: Extension[] }>('/api/extensions'),
  saveExtension: (ext: Partial<Extension> & { kind: Extension['kind']; name: string }) =>
    request<{ extension: Extension }>('/api/extensions', { method: 'POST', body: JSON.stringify(ext) }),
  toggleExtension: (id: string, enabled: boolean) =>
    request<{ extension: Extension }>(`/api/extensions/${id}`, { method: 'PATCH', body: JSON.stringify({ enabled }) }),
  deleteExtension: (id: string) => request<{ removed: boolean }>(`/api/extensions/${id}`, { method: 'DELETE' }),
};

export interface StreamHandlers {
  onDelta: (text: string) => void;
  onReasoning: (text: string) => void;
  onToolCall: (name: string, args: string) => void;
  onUsage: (usage: { promptTokens?: number; completionTokens?: number }) => void;
  onDone: () => void;
}

export interface StreamOptions {
  /** Hard cap for the reply so a rambling model can never hang the UI. */
  maxTokens?: number;
  temperature?: number;
  /** Enables Qwen3/3.5-style reasoning when the chat template supports it. */
  thinking?: boolean;
  /** Optional system prompt prepended to the request only. */
  system?: string;
}

/**
 * Streams an OpenAI-compatible chat completion. Parses both `reasoning_content`
 * and `reasoning` (llama.cpp / DeepSeek-style) fields, plus tool call deltas.
 */
export async function streamChat(
  model: string,
  messages: ChatMessage[],
  signal: AbortSignal,
  handlers: StreamHandlers,
  options: StreamOptions = {},
): Promise<void> {
  const token = getKey();
  const wire: Record<string, unknown>[] = messages
    .filter((m) => !m.error && !m.pending && (m.role === 'user' || m.role === 'assistant' || m.role === 'system'))
    .map((m) => {
      const base: Record<string, unknown> = { role: m.role, content: m.content };
      if (m.assistantToolCalls?.length) base.tool_calls = m.assistantToolCalls;
      return base;
    });
  const system = options.system?.trim();
  if (system) wire.unshift({ role: 'system', content: system });

  const res = await fetch(`${apiBase()}/v1/chat/completions`, {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({
      model,
      messages: wire,
      stream: true,
      stream_options: { include_usage: true },
      temperature: options.temperature ?? 0.7,
      max_tokens: options.maxTokens ?? 1024,
      chat_template_kwargs: { enable_thinking: options.thinking ?? false },
    }),
  });
  if (!res.ok) throw new ApiError(res.status, await extractError(res));
  if (!res.body) throw new Error('Streaming is not supported by this browser.');

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let sawDone = false;

  const handleLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed.startsWith('data:')) return;
    const payload = trimmed.slice(5).trim();
    if (payload === '[DONE]') {
      sawDone = true;
      return;
    }
    let json: any;
    try {
      json = JSON.parse(payload);
    } catch {
      return;
    }
    if (json.usage) {
      handlers.onUsage({ promptTokens: json.usage.prompt_tokens, completionTokens: json.usage.completion_tokens });
    }
    const choice = json.choices?.[0];
    if (!choice) return;
    const delta = choice.delta ?? {};
    if (typeof delta.reasoning_content === 'string' && delta.reasoning_content) handlers.onReasoning(delta.reasoning_content);
    if (typeof delta.reasoning === 'string' && delta.reasoning) handlers.onReasoning(delta.reasoning);
    if (typeof delta.content === 'string' && delta.content) handlers.onDelta(delta.content);
    if (Array.isArray(delta.tool_calls)) {
      for (const call of delta.tool_calls) {
        handlers.onToolCall(call.function?.name ?? call.name ?? '', call.function?.arguments ?? call.arguments ?? '');
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 1);
      handleLine(line);
    }
  }
  if (buffer) handleLine(buffer);
  if (!sawDone) {
    /* some servers close without [DONE]; treat as complete */
  }
  handlers.onDone();
}

export type { Artifact };
