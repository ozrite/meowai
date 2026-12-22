import type {
  Artifact, Bootstrap, ChatFile, ChatImage, ChatMessage, DoctorReport, Extension, HubModelDetail, HubPreset,
  HubSearchResponse, Inventory, LoadedInfo, ModelGroupView, Overview, PublicKey, Settings, ToolCallResponse, ToolInfo,
  VoiceList, ChatSession, ContextSessionMeta,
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

/** The local engine connection dropped mid-reply (model unloaded / server restarted). */
export class NetworkDropError extends Error {
  constructor(message = 'Lost connection to the local engine before the reply finished.') {
    super(message);
    this.name = 'NetworkDropError';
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

/** Synthesize speech with the local daemon (macOS `say` WAV). Throws on failure. */
export async function speakWav(text: string, voice?: string, rate?: number): Promise<Blob> {
  const token = getKey();
  const res = await fetch(`${apiBase()}/api/voice/speak`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ text, ...(voice ? { voice } : {}), ...(rate ? { rate } : {}) }),
  });
  if (!res.ok) throw new ApiError(res.status, await extractError(res));
  return await res.blob();
}

/**
 * Stream speech from the local daemon as raw PCM (LEI16, mono, 22050 Hz) while
 * `say` is still synthesising, so playback starts in under a second.
 */
export async function streamSpeech(
  text: string,
  voice: string | undefined,
  rate: number | undefined,
  signal: AbortSignal,
  onPcm: (pcm: Int16Array, sampleRate: number) => void,
): Promise<void> {
  const token = getKey();
  let res: Response;
  try {
    res = await fetch(`${apiBase()}/api/voice/stream`, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ text, ...(voice ? { voice } : {}), ...(rate ? { rate } : {}) }),
    });
  } catch (e) {
    if (signal.aborted) throw e;
    throw new NetworkDropError('Could not reach the local engine for speech.');
  }
  if (!res.ok) throw new ApiError(res.status, await extractError(res));
  const sampleRate = Number(res.headers.get('x-meowai-sample-rate')) || 22050;
  const reader = res.body?.getReader();
  if (!reader) throw new Error('Streaming speech is not supported in this browser.');
  let leftover: Uint8Array | null = null;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.length === 0) continue;
      let buf: Uint8Array;
      if (leftover) {
        buf = new Uint8Array(leftover.length + value.length);
        buf.set(leftover);
        buf.set(value, leftover.length);
        leftover = null;
      } else {
        buf = value;
      }
      const evenLen = buf.length & ~1;
      if (evenLen < buf.length) leftover = buf.slice(evenLen);
      if (evenLen >= 2) {
        const ab = new ArrayBuffer(evenLen);
        new Uint8Array(ab).set(buf.subarray(0, evenLen));
        onPcm(new Int16Array(ab), sampleRate);
      }
    }
  } catch (e) {
    if (signal.aborted) throw e;
    throw new NetworkDropError('The speech stream was interrupted.');
  }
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
  hubSearch: (q: string, limit = 24, uncensoredOnly = false, recommended = true) =>
    request<HubSearchResponse>(
      `/api/hub/search?q=${encodeURIComponent(q)}&limit=${limit}${uncensoredOnly ? '&uncensoredOnly=true' : ''}&recommended=${recommended ? 'true' : 'false'}`,
    ),
  hubModel: (repoId: string, refresh = false) =>
    request<HubModelDetail>(`/api/hub/model?repoId=${encodeURIComponent(repoId)}${refresh ? '&refresh=1' : ''}`),
  download: (repoId: string, variantKey: string, withDraft = false, withProjector = false) =>
    request<{ groupId: string; started: boolean }>('/api/hub/download', {
      method: 'POST',
      body: JSON.stringify({ repoId, variantKey, withDraft, withProjector }),
    }),
  cancelDownload: (groupId: string) =>
    request<{ cancelled: boolean }>('/api/hub/cancel', { method: 'POST', body: JSON.stringify({ groupId }) }),

  models: () => request<{ models: ModelGroupView[] }>('/api/models'),
  load: (groupId: string, contextSize?: number) =>
    request<{ loaded: LoadedInfo | null }>('/api/models/load', {
      method: 'POST',
      body: JSON.stringify(contextSize ? { groupId, contextSize } : { groupId }),
    }),
  unload: () =>
    request<{ loaded: LoadedInfo | null; unloaded?: boolean; busy?: boolean; note?: string }>('/api/models/unload', {
      method: 'POST',
    }),
  deleteModel: (groupId: string) =>
    request<{ removed: unknown }>('/api/models/delete', { method: 'POST', body: JSON.stringify({ groupId }) }),
  resumeModel: (groupId?: string) =>
    request<{ started: string[] }>('/api/models/resume', { method: 'POST', body: JSON.stringify(groupId ? { groupId } : {}) }),
  getDraft: (groupId: string, filename?: string) =>
    request<{ groupId: string; filename: string; started: boolean }>('/api/models/draft', {
      method: 'POST',
      body: JSON.stringify(filename ? { groupId, filename } : { groupId }),
    }),
  removeDraft: (groupId: string) =>
    request<{ removed: string[]; groupId: string }>('/api/models/draft/remove', {
      method: 'POST',
      body: JSON.stringify({ groupId }),
    }),
  getProjector: (groupId: string, filename?: string) =>
    request<{ groupId: string; filename: string; started: boolean }>('/api/models/projector', {
      method: 'POST',
      body: JSON.stringify(filename ? { groupId, filename } : { groupId }),
    }),
  removeProjector: (groupId: string) =>
    request<{ removed: string[]; groupId: string }>('/api/models/projector/remove', {
      method: 'POST',
      body: JSON.stringify({ groupId }),
    }),

  /** Context Streaming Engine: full-fidelity chat sessions on disk in ~/.meowai/context. */
  contextSessions: () =>
    request<{ sessions: ContextSessionMeta[]; dir: string; files: number; bytes: number }>('/api/context/sessions'),
  contextGet: (id: string) =>
    request<{ session: ChatSession }>(`/api/context/sessions/${encodeURIComponent(id)}`),
  contextPut: (id: string, session: ChatSession) =>
    request<{ session: ContextSessionMeta }>(`/api/context/sessions/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(session),
    }),
  contextDelete: (id: string) =>
    request<{ removed: boolean; id: string }>(`/api/context/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  /** Persist the client-built Graph Memory snapshot (JSON) under ~/.meowai/context/graph. */
  contextGraph: (id: string, graph: unknown) =>
    request<{ saved: boolean; path?: string; bytes?: number }>(`/api/context/graph/${encodeURIComponent(id)}`, {
      method: 'POST',
      body: JSON.stringify(graph),
    }),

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

  /** Enabled agent tools (built-ins + MCP servers) the model may call. */
  voices: () => request<VoiceList>('/api/voice/voices'),
  transcribe: (audio: string, language?: string) =>
    request<{ text: string }>('/api/voice/transcribe', { method: 'POST', body: JSON.stringify({ audio, language }) }),
  tools: () => request<{ tools: ToolInfo[] }>('/api/tools'),
  callTool: (name: string, input: unknown) =>
    request<ToolCallResponse>('/api/tools/call', { method: 'POST', body: JSON.stringify({ name, arguments: input }) }),
};

export interface ToolCallDelta {
  id?: string;
  name: string;
  arguments: string;
}

export interface StreamHandlers {
  onDelta: (text: string) => void;
  onReasoning: (text: string) => void;
  /** Fired once per stream when the model requested tool calls. */
  onToolCalls?: (calls: ToolCallDelta[]) => void;
  onUsage: (usage: { promptTokens?: number; completionTokens?: number }) => void;
  onDone: () => void;
}

export interface StreamOptions {
  /** Hard cap for the reply so a rambling model can never hang the UI. */
  maxTokens?: number;
  temperature?: number;
  /** Nucleus sampling cutoff (top_p), 0.05..1. */
  topP?: number;
  /** Top-K sampling cutoff (0 = off). */
  topK?: number;
  /** Repetition penalty (repeat_penalty), 0.5..2. */
  repeatPenalty?: number;
  /** Seed for reproducible replies; omitted or -1 = random. */
  seed?: number;
  /** Enables Qwen3/3.5-style reasoning when the chat template supports it. */
  thinking?: boolean;
  /** Optional system prompt prepended to the request only. */
  system?: string;
  /** OpenAI-style tool definitions offered to the model. */
  tools?: unknown[];
  /** Raw earlier turns (assistant tool_calls + tool results) appended after the normal wire. */
  extraMessages?: unknown[];
}

const RETRIEVAL_STOPWORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has',
  'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'did', 'get', 'let', 'put', 'say', 'she',
  'too', 'use', 'with', 'this', 'that', 'from', 'they', 'what', 'when', 'where', 'which', 'while', 'about', 'above', 'after',
  'again', 'also', 'been', 'before', 'being', 'below', 'between', 'both', 'could', 'does', 'doing', 'down', 'during', 'each',
  'few', 'further', 'have', 'having', 'here', 'into', 'just', 'more', 'most', 'only', 'other', 'over', 'same', 'should',
  'some', 'such', 'than', 'their', 'them', 'then', 'there', 'these', 'those', 'through', 'under', 'until', 'very', 'were',
  'will', 'would', 'your', 'please', 'tell', 'file', 'attached', 'document', 'text', 'according', 'using', 'based',
]);

function splitChunks(text: string, size = 900): string[] {
  const chunks: string[] = [];
  const clean = text.replace(/\r\n/g, '\n');
  if (clean.length <= size) return [clean];
  let start = 0;
  while (start < clean.length) {
    let end = Math.min(clean.length, start + size);
    if (end < clean.length) {
      // Prefer a paragraph or sentence boundary near the target size.
      const slice = clean.slice(start, end);
      const br = Math.max(slice.lastIndexOf('\n\n'), slice.lastIndexOf('\n'), slice.lastIndexOf('. '));
      if (br > size * 0.55) end = start + br + 1;
    }
    chunks.push(clean.slice(start, end));
    start = end;
    if (start >= clean.length) break;
  }
  return chunks;
}

/** Pick the most relevant passages for the user's question when a file won't fit in the budget. */
export function relevantExcerpt(text: string, query: string, budget: number): { text: string; clipped: boolean } {
  const clean = text.replace(/\r\n/g, '\n');
  if (clean.length <= budget) return { text: clean, clipped: false };
  const chunks = splitChunks(clean);
  const terms = [...new Set((query.toLowerCase().match(/[a-z0-9_]{3,}/g) ?? []).filter((w) => !RETRIEVAL_STOPWORDS.has(w)))];
  const scored = chunks.map((c, i) => {
    const low = c.toLowerCase();
    let score = 0;
    for (const t of terms) {
      let at = low.indexOf(t);
      while (at >= 0) {
        score += 1;
        at = low.indexOf(t, at + t.length);
      }
    }
    return { i, len: c.length, score };
  });
  const picked = new Set<number>();
  let used = 0;
  // Keyword hits first (highest density wins; ties keep earlier text).
  for (const s of [...scored].sort((a, b) => b.score - a.score || a.i - b.i)) {
    if (s.score <= 0) break;
    if (used + s.len > budget) continue;
    picked.add(s.i);
    used += s.len;
    if (used >= budget * 0.92) break;
  }
  // No keyword hit (e.g. "summarise this") or leftover room: take the opening chunks.
  for (const s of scored) {
    if (used + s.len > budget) continue;
    picked.add(s.i);
    used += s.len;
  }
  const ordered = [...picked].sort((a, b) => a - b).map((i) => chunks[i]);
  return { text: ordered.join('\n…\n'), clipped: true };
}

/** Append local file contents to a user message; the latest turn gets a bigger context budget. */
function userContentWithFiles(m: ChatMessage, budget: number): string {
  const files: ChatFile[] = m.files ?? [];
  if (!files.length) return m.content;
  const perFile = Math.max(1400, Math.floor(budget / files.length));
  const blocks = files.map((f) => {
    const ex = relevantExcerpt(f.text, m.content, perFile);
    const notes = [f.truncated ? 'trimmed on attach' : '', ex.clipped ? 'most relevant excerpts' : ''].filter(Boolean).join(', ');
    return `\n--- attached file: ${f.name} (${f.size} bytes${notes ? `; ${notes}` : ''}) ---\n${ex.text}`;
  });
  return `${m.content}\n\n[The user attached these local files from their computer. Use them when relevant and cite them by name.]\n${blocks.join('\n')}`;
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
  // Rebuild a valid OpenAI wire from stored chat messages. A finished assistant
  // message that used tools is expanded into: assistant(tool_calls) → tool
  // results → assistant(final answer), so the model sees its own history.
  const built: Record<string, unknown>[] = [];
  for (const m of messages) {
    if (m.error || m.pending || !(m.role === 'user' || m.role === 'assistant' || m.role === 'system')) continue;
    if (m.role === 'assistant') {
      const done = (m.toolCalls ?? []).filter((tc) => !!tc.id);
      if (done.length) {
        built.push({
          role: 'assistant',
          content: '',
          tool_calls: done.map((tc) => ({
            id: tc.id,
            type: 'function',
            function: { name: tc.name, arguments: tc.arguments || '{}' },
          })),
        });
        for (const tc of done) {
          built.push({
            role: 'tool',
            tool_call_id: tc.id,
            content: tc.error ? `Error: ${tc.error}` : tc.output ?? '',
          });
        }
        if (m.content) built.push({ role: 'assistant', content: m.content });
        continue;
      }
      if (!m.content) continue;
      built.push({ role: 'assistant', content: m.content });
      continue;
    }
    if (m.role === 'user') {
      const latest = m === messages[messages.length - 1];
      let text = m.files?.length ? userContentWithFiles(m, latest ? 12000 : 2500) : m.content;
      const videos = m.videos ?? [];
      const images: ChatImage[] = [
        ...(m.attachments ?? []),
        ...videos.flatMap((v) =>
          (v.frameData ?? []).map((fr, i, all) => ({
            name: v.name,
            mime: 'image/jpeg',
            dataUrl: fr.dataUrl,
            note: `frame ${i + 1}/${all.length} at ${fr.t.toFixed(1)}s`,
          })),
        ),
      ];
      if (videos.length) {
        text += `\n\n[The user attached local video: ${videos
          .map((v) => `${v.name}${v.durationSec ? ` (${v.durationSec.toFixed(1)}s)` : ''}`)
          .join(', ')}. The following images are sampled frames in time order — describe the motion/sequence using them.]`;
      }
      if (images.length) {
        built.push({
          role: 'user',
          content: [
            { type: 'text', text: text || 'Look at the attached image(s).' },
            ...images.map((a) => ({
              type: 'image_url',
              image_url: { url: a.dataUrl },
              ...(a.note ? { note: a.note } : {}),
            })),
          ],
        });
      } else {
        built.push({ role: 'user', content: text });
      }
    } else {
      built.push({ role: m.role, content: m.content });
    }
  }
  const wire: Record<string, unknown>[] = built;
  const system = options.system?.trim();
  if (system) wire.unshift({ role: 'system', content: system });

  const allMessages: Record<string, unknown>[] = [...wire, ...((options.extraMessages as Record<string, unknown>[] | undefined) ?? [])];
  let res: Response;
  try {
    res = await fetch(`${apiBase()}/v1/chat/completions`, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({
        model,
        messages: allMessages,
        stream: true,
        stream_options: { include_usage: true },
        temperature: options.temperature ?? 0.7,
        ...(typeof options.topP === 'number' ? { top_p: options.topP } : {}),
        ...(typeof options.topK === 'number' && options.topK > 0 ? { top_k: options.topK } : {}),
        ...(typeof options.repeatPenalty === 'number' ? { repeat_penalty: options.repeatPenalty } : {}),
        ...(typeof options.seed === 'number' && options.seed >= 0 ? { seed: options.seed } : {}),
        max_tokens: options.maxTokens ?? 1024,
        chat_template_kwargs: { enable_thinking: options.thinking ?? false },
        ...(options.tools?.length ? { tools: options.tools, tool_choice: 'auto' } : {}),
      }),
    });
  } catch (e) {
    if (signal.aborted) throw e;
    throw new NetworkDropError(
      'Could not reach the local engine (it may be restarting). MeowAI will retry automatically.',
    );
  }
  if (!res.ok) throw new ApiError(res.status, await extractError(res));
  if (!res.body) throw new Error('Streaming is not supported by this browser.');

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let sawDone = false;
  const toolAcc = new Map<number, ToolCallDelta>();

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
        const idx = typeof call.index === 'number' ? call.index : toolAcc.size;
        const cur = toolAcc.get(idx) ?? { id: undefined, name: '', arguments: '' };
        if (call.id) cur.id = call.id;
        cur.name += call.function?.name ?? call.name ?? '';
        cur.arguments += call.function?.arguments ?? call.arguments ?? '';
        toolAcc.set(idx, cur);
      }
    }
  };

  try {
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
  } catch (e) {
    if (signal.aborted) throw e;
    throw new NetworkDropError(
      'The local engine stopped mid-reply (it may have been unloaded or restarted). Your chat is saved — retrying now.',
    );
  }
  if (buffer) handleLine(buffer);
  if (!sawDone) {
    /* some servers close without [DONE]; treat as complete */
  }
  if (toolAcc.size) {
    handlers.onToolCalls?.(
      [...toolAcc.entries()].sort((a, b) => a[0] - b[0]).map(([, c]) => c),
    );
  }
  handlers.onDone();
}

export type { Artifact };
