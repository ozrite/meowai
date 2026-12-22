import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, NetworkDropError, streamChat, streamSpeech } from "../api";
import { pageConversation } from "../contextPager";
import type { AppCtx } from "../App";
import { CatLogo, Icon } from "../components/Icons";
import { ConfirmDialog, FitPill, ProgressBar } from "../components/Ui";
import { Markdown } from "../components/Markdown";
import type { ChatFile, ChatImage, ChatMessage, ChatSession, ChatToolCall, ChatVideo, LoadedInfo, ModelGroupView, ToolInfo, VoiceInfo } from "../types";
import {
  appendMessages,
  createSession,
  deleteSession,
  dropFromMessage,
  getInflight,
  hydrateFromDaemon,
  patchMessage,
  persistGraph,
  renameSession,
  setActiveSession,
  setInflight,
  useChatStore,
} from "../chatStore";
import { setLive, useLive } from "../live";
import { modelLabel } from "../lib";
import { copyText, cx, formatBytes, formatDuration, uid } from "../lib";
import { errText } from "./Models";

/** Strip Markdown/code formatting so text-to-speech reads naturally. */
function plainForSpeech(raw: string): string {
  return raw
    .replace(/```[\s\S]*?```/g, " code block ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/[*_>#~|]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 14000);
}

const MODEL_KEY = "meowai.selectedModel";
const SETTINGS_KEY = "meowai.chatSettings";
// Local document attachments (kept in this browser; only sent to the local model).
const MAX_ATTACH_FILES = 6;
const MAX_ATTACH_CHARS = 80_000;
const ATTACH_TOTAL_CHARS = 160_000;
const MAX_ATTACH_BYTES = 4 * 1024 * 1024;
const MAX_IMAGES = 4;
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_VIDEOS = 2;
const MAX_VIDEO_BYTES = 40 * 1024 * 1024;
const MAX_VIDEO_FRAMES = 4;
const MAX_DOC_BYTES = 25 * 1024 * 1024;
const MAX_PDF_PAGES = 60;
const ATTACH_EXT =
  /\.(txt|md|markdown|csv|tsv|json|jsonl|yaml|yml|toml|log|xml|html|htm|css|js|jsx|ts|tsx|py|rs|go|java|c|h|cpp|hpp|cs|rb|php|sh|bash|zsh|sql|ini|cfg|conf|tex|srt|vtt|env)$/i;

type MediaKind = "image" | "video" | "pdf" | "docx" | "text" | "skip";

function mediaKind(f: File): MediaKind {
  const n = f.name.toLowerCase();
  if (f.type.startsWith("image/") || /\.(png|jpe?g|webp|gif|bmp|avif)$/.test(n)) return "image";
  if (f.type.startsWith("video/") || /\.(mp4|webm|mov|m4v)$/.test(n)) return "video";
  if (f.type === "application/pdf" || n.endsWith(".pdf")) return "pdf";
  if (n.endsWith(".docx")) return "docx";
  if (ATTACH_EXT.test(f.name) || f.type.startsWith("text/")) return "text";
  return "skip";
}

function readDataUrl(f: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result || ""));
    r.onerror = () => reject(new Error("could not read file"));
    r.readAsDataURL(f);
  });
}

/** Downscale/re-encode an image so it stays small enough to keep in this browser. */
async function shrinkImage(dataUrl: string, maxDim = 1024, quality = 0.84): Promise<string> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("could not decode image"));
    el.src = dataUrl;
  });
  const iw = img.naturalWidth || 1;
  const ih = img.naturalHeight || 1;
  const scale = Math.min(1, maxDim / Math.max(iw, ih));
  const w = Math.max(1, Math.round(iw * scale));
  const h = Math.max(1, Math.round(ih * scale));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d");
  if (!g) return dataUrl;
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, w, h);
  g.drawImage(img, 0, 0, w, h);
  return c.toDataURL("image/jpeg", quality);
}

let pdfjsPromise: Promise<typeof import("pdfjs-dist")> | null = null;
async function loadPdfjs() {
  if (!pdfjsPromise) {
    pdfjsPromise = (async () => {
      const lib = await import("pdfjs-dist");
      const worker = (await import("pdfjs-dist/build/pdf.worker.min.mjs?url")).default;
      lib.GlobalWorkerOptions.workerSrc = worker;
      return lib;
    })();
  }
  return pdfjsPromise;
}

async function extractPdfText(f: File): Promise<string> {
  const lib = await loadPdfjs();
  const data = new Uint8Array(await f.arrayBuffer());
  const task = lib.getDocument({ data });
  const doc = await task.promise;
  try {
    const pages = Math.min(doc.numPages, MAX_PDF_PAGES);
    const out: string[] = [];
    for (let i = 1; i <= pages; i++) {
      const page = await doc.getPage(i);
      const tc = await page.getTextContent();
      const line = tc.items.map((it) => (it && typeof it === "object" && "str" in it ? String((it as { str?: string }).str ?? "") : "")).join(" ");
      if (line.trim()) out.push(`[Page ${i}]\n${line.replace(/\s+/g, " ").trim()}`);
    }
    if (doc.numPages > pages) out.push(`[... ${doc.numPages - pages} more pages not extracted ...]`);
    return out.join("\n\n");
  } finally {
    void task.destroy();
  }
}

async function extractDocxText(f: File): Promise<string> {
  const { unzipSync } = await import("fflate");
  const zip = unzipSync(new Uint8Array(await f.arrayBuffer()));
  const doc = zip["word/document.xml"];
  if (!doc) return "";
  const xml = new TextDecoder().decode(doc);
  return xml
    .replace(/<\/w:p>/g, "\n")
    .replace(/<w:tab\/>/g, "\t")
    .replace(/<w:br\/>/g, "\n")
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** Sample a few frames (first quarter … last quarter) from a local video via <video>+<canvas>. */
async function grabVideoFrames(f: File): Promise<{ durationSec: number; poster: string; frames: { dataUrl: string; t: number }[] }> {
  const url = URL.createObjectURL(f);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  try {
    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => reject(new Error("video took too long to load")), 12000);
      video.onloadedmetadata = () => {
        window.clearTimeout(timer);
        resolve();
      };
      video.onerror = () => {
        window.clearTimeout(timer);
        reject(new Error("this browser cannot decode that video codec"));
      };
    });
    const duration = Number.isFinite(video.duration) && video.duration > 0 ? Math.min(video.duration, 3600) : 1;
    const count = Math.min(MAX_VIDEO_FRAMES, duration > 15 ? 4 : 3);
    const scale = Math.min(1, 768 / Math.max(video.videoWidth || 640, 1));
    const w = Math.max(1, Math.round((video.videoWidth || 640) * scale));
    const h = Math.max(1, Math.round((video.videoHeight || 360) * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const g = canvas.getContext("2d");
    if (!g) throw new Error("canvas unavailable");
    const frames: { dataUrl: string; t: number }[] = [];
    for (let i = 0; i < count; i++) {
      const t = (duration * (i + 0.5)) / count;
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(() => reject(new Error("video seek timed out")), 6000);
        video.onseeked = () => {
          window.clearTimeout(timer);
          resolve();
        };
        try {
          video.currentTime = Math.min(Math.max(0.02, duration - 0.05), Math.max(0.02, t));
        } catch {
          window.clearTimeout(timer);
          reject(new Error("video seek failed"));
        }
      });
      g.drawImage(video, 0, 0, w, h);
      frames.push({ t, dataUrl: canvas.toDataURL("image/jpeg", 0.78) });
    }
    const poster = frames.length ? await shrinkImage(frames[0].dataUrl, 320, 0.7) : "";
    return { durationSec: duration, poster, frames };
  } finally {
    video.removeAttribute("src");
    try {
      video.load();
    } catch {
      /* ignore */
    }
    URL.revokeObjectURL(url);
  }
}

interface ChatSettings {
  temperature: number;
  /** Nucleus sampling cutoff (top_p). */
  topP: number;
  /** Top-K cutoff (0 = off). */
  topK: number;
  /** Repetition penalty for llama.cpp. */
  repeatPenalty: number;
  /** -1 = random seed each reply; a fixed number makes replies reproducible. */
  seed: number;
  maxTokens: number;
  system: string;
  thinking: boolean;
  /** Let the model call MeowAI's internet, browser, computer and MCP tools. */
  agent: boolean;
  /** Allow images and video frames (requires a vision projector on the model). */
  vision: boolean;
  /** System TTS voice name; empty = default. */
  voice: string;
  /** Speaking rate (words/min-ish passed to `say -r`). */
  voiceRate: number;
  /** Automatically read finished replies aloud. */
  autoRead: boolean;
  /** BCP-47 language for dictation. */
  dictationLang: string;
  /** Requested context window in tokens; 0 = automatic (recommended by the engine). */
  contextSize: number;
  /** Context Streaming Engine: page older turns through disk when the chat outgrows the model window. */
  contextStreaming: boolean;
  /** Logical conversation memory limit in tokens (full history stays on disk). */
  memoryTokens: number;
  /** Schema version for migrating old saved defaults. */
  settingsVersion?: number;
}

const DEFAULT_SETTINGS: ChatSettings = {
  temperature: 0.7, topP: 0.95, topK: 40, repeatPenalty: 1.0, seed: -1, maxTokens: 2048, system: "",
  thinking: false, agent: true, vision: true, voice: "", voiceRate: 185, autoRead: false, dictationLang: "en-US",
  contextSize: 0, contextStreaming: true, memoryTokens: 1_048_576, settingsVersion: 2,
};

/** One-click system prompts, like the prompt library in LM Studio / Msty. */
const PROMPT_PRESETS: { id: string; label: string; system: string }[] = [
  { id: "default", label: "Default", system: "" },
  { id: "concise", label: "Concise", system: "Be concise and direct. Answer in the fewest words that fully answer the question. Use bullet points for lists." },
  { id: "engineer", label: "Senior engineer", system: "You are a senior software engineer. Give correct, production-quality code with brief explanations. Prefer clarity over cleverness and point out edge cases." },
  { id: "teacher", label: "Explain simply", system: "You are a patient teacher. Explain concepts in plain language with a concrete example, then finish with a two-sentence summary." },
  { id: "editor", label: "Editor", system: "You are a sharp editor. Improve clarity, structure and tone while keeping the author's voice. Show the revised text first, then a short list of what changed." },
  { id: "analyst", label: "Analyst", system: "You are a rigorous analyst. State your assumptions, show your reasoning step by step, and separate facts from estimates." },
];

function loadSettings(): ChatSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    const p = JSON.parse(raw) as Partial<ChatSettings>;
    // v1 saved the old 1024-token default explicitly; treat that as unset and move to the new 2048 default.
    const legacy = p.settingsVersion !== 2;
    return {
      temperature: typeof p.temperature === "number" && p.temperature >= 0 && p.temperature <= 2 ? p.temperature : 0.7,
      topP: typeof p.topP === "number" && p.topP >= 0.05 && p.topP <= 1 ? p.topP : 0.95,
      topK: typeof p.topK === "number" && p.topK >= 0 && p.topK <= 200 ? Math.round(p.topK) : 40,
      repeatPenalty: typeof p.repeatPenalty === "number" && p.repeatPenalty >= 0.5 && p.repeatPenalty <= 2 ? p.repeatPenalty : 1.0,
      seed: typeof p.seed === "number" && Number.isFinite(p.seed) ? Math.max(-1, Math.min(2147483647, Math.round(p.seed))) : -1,
      maxTokens: typeof p.maxTokens === "number" && p.maxTokens >= 32 && p.maxTokens <= 32768 ? (legacy && p.maxTokens === 1024 ? 2048 : Math.round(p.maxTokens)) : 2048,
      system: typeof p.system === "string" ? p.system.slice(0, 8000) : "",
      thinking: p.thinking === true,
      agent: p.agent !== false,
      vision: p.vision !== false,
      voice: typeof p.voice === "string" ? p.voice.slice(0, 60) : "",
      voiceRate: typeof p.voiceRate === "number" && p.voiceRate >= 100 && p.voiceRate <= 300 ? Math.round(p.voiceRate) : 185,
      autoRead: p.autoRead === true,
      dictationLang: typeof p.dictationLang === "string" && p.dictationLang ? p.dictationLang.slice(0, 12) : "en-US",
      contextSize: typeof p.contextSize === "number" && Number.isFinite(p.contextSize) && p.contextSize >= 0 && p.contextSize <= 1_048_576 ? Math.round(p.contextSize) : 0,
      contextStreaming: p.contextStreaming !== false,
      memoryTokens: typeof p.memoryTokens === "number" && p.memoryTokens >= 8192 && p.memoryTokens <= 4_194_304 ? Math.round(p.memoryTokens) : 1_048_576,
      settingsVersion: 2,
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

const AGENT_SYSTEM = [
  "You are running inside MeowAI Agent mode on the user's computer.",
  "You can call the provided tools whenever they help: web_search, web_fetch and browser for anything on the internet; read_file, list_dir, write_file and run_command for local files in the user's home folder; and any connected MCP tools.",
  "Work efficiently: you get at most 5 tool rounds for this reply. Start with ONE web_search (or one clear tool call). Use web_fetch only on specific result URLs that look relevant — never fetch news homepages or search pages just to browse, and fetch at most 2–3 pages total. Never call the same tool with the same arguments twice.",
  "As soon as you have enough information, STOP calling tools and write the user a clear final answer grounded in the tool results (mention sources briefly).",
  "For list requests (for example \"top 100 news\"), call web_search ONCE with maxResults set to the requested count (up to 100) and a broad query like \"top world news today\"; then list ALL items the tool returned, compactly, one per line as \"Outlet — Headline\" with no descriptions. Only add a one-line note if fewer than requested came back (say how many were available) — never stop after a handful and never repeat searches to pad the list.",
  "Use valid JSON arguments for every tool call. Never invent tool output. If a tool fails, say briefly what failed, try one sensible alternative at most, then answer with what you have. Keep answers concise.",
].join(" ");

function prettyToolOutput(output?: string, error?: string): string {
  const raw = output ?? error ?? "";
  try {
    return JSON.stringify(JSON.parse(raw), null, 2).slice(0, 5000);
  } catch {
    return raw.slice(0, 5000);
  }
}

const STARTERS = [
  { icon: "spark", label: "Explain a hard idea simply", prompt: "Explain how sparse mixture-of-experts models can run on a laptop with limited memory, in plain language." },
  { icon: "extensions", label: "Write some code", prompt: "Write a small, production-quality Python function that retries an HTTP request with exponential backoff and jitter. Include brief notes." },
  { icon: "models", label: "Plan a project", prompt: "Help me plan a focused one-week project to learn local LLM inference. Give a practical day-by-day outline." },
  { icon: "brain", label: "Think it through", prompt: "A café sells two drinks: a large one costs $4.20 and a small one costs $2.80. In one morning it sells 73 drinks for $252.00. How many of each did it sell? Show your reasoning." },
] as const;

function titleFrom(text: string): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return "New chat";
  return clean.length > 48 ? `${clean.slice(0, 47).trimEnd()}…` : clean;
}

function modelDescription(m: ModelGroupView | undefined): string {
  if (!m) return "No model selected";
  const bits = ["GGUF"];
  if (m.quant) bits.push(m.quant);
  if (m.fit?.label) bits.push(m.fit.label);
  return bits.join(" · ");
}

/** Extra description shown while a model is live, highlighting the Stream engine. */
function liveModeDescription(loaded: LoadedInfo | null | undefined, groupId: string | undefined): string | null {
  if (!loaded || !groupId || loaded.groupId !== groupId) return null;
  const bits: string[] = [];
  if (loaded.streaming) {
    bits.push(loaded.modeLabel ?? "MeowAI Stream");
    bits.push(loaded.cacheMib ? `${formatBytes(loaded.cacheMib * 1024 * 1024)} expert cache` : "MoE streaming");
  }
  if (loaded.spec) {
    if (loaded.spec === "ngram") bits.push("n-gram boost");
    else if (loaded.spec.startsWith("mtp")) bits.push("MTP draft boost");
    else if (loaded.spec.startsWith("dflash")) bits.push("DFlash draft boost");
    else bits.push(`${loaded.spec} boost`);
  }
  if (loaded.vision) bits.push("vision");
  return bits.length ? bits.join(" · ") : null;
}

/** Live token estimate from streamed characters. */
function estTokens(len: number): number {
  return Math.round(len / 4);
}


function greetingLine(): string {
  const d = new Date();
  const h = d.getHours();
  const part = h < 5 ? "Late night" : h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : h < 21 ? "Good evening" : "Good night";
  return `${part} · ${d.toLocaleDateString(undefined, { weekday: "long" })}`;
}

export default function ChatPage({ ctx }: { ctx: AppCtx }) {
  const { sessions, activeId, inflight } = useChatStore();
  const live = useLive();

  const [models, setModels] = useState<ModelGroupView[]>([]);
  const [modelId, setModelId] = useState<string>(() => localStorage.getItem(MODEL_KEY) ?? "");
  const [modelMenu, setModelMenu] = useState(false);
  const [modelQuery, setModelQuery] = useState("");
  const [ejecting, setEjecting] = useState(false);
  const [settings, setSettings] = useState<ChatSettings>(loadSettings);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [editingMsg, setEditingMsg] = useState<{ id: string; text: string } | null>(null);
  /** Enabled tools from the daemon: built-in internet/browser/computer + MCP. */
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [input, setInput] = useState("");
  const [pendingFiles, setPendingFiles] = useState<ChatFile[]>([]);
  const [pendingImages, setPendingImages] = useState<ChatImage[]>([]);
  const [pendingVideos, setPendingVideos] = useState<ChatVideo[]>([]);
  const [readingFiles, setReadingFiles] = useState(false);
  // Load the full chat history from the daemon's on-disk session store.
  useEffect(() => {
    void hydrateFromDaemon().catch(() => undefined);
  }, []);

  // Voice: system TTS voices, dictation state, and the message being read aloud.
  const [voices, setVoices] = useState<VoiceInfo[]>([]);
  const [ttsReady, setTtsReady] = useState(true);
  const [whisperReady, setWhisperReady] = useState(false);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const recogRef = useRef<any>(null);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const mediaChunksRef = useRef<Blob[]>([]);
  const dictBaseRef = useRef("");
  const dictFinalRef = useRef("");
  /** Monotonic id for the active dictation session; stale callbacks are ignored. */
  const dictSessionRef = useRef(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  /** Active streaming-TTS abort controller + Web Audio context (closed on stop). */
  const speechAbortRef = useRef<AbortController | null>(null);
  const speechCtxRef = useRef<AudioContext | null>(null);
  const speechIdRef = useRef<string | null>(null);
  const speakNowRef = useRef<((text: string, id: string) => Promise<void>) | null>(null);
  /** `<model>:<requested ctx>:<actual ctx>` last applied — prevents reload loops when the engine clamps a context. */
  const ctxAppliedRef = useRef("");
  const [notice, setNotice] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<ChatSession | null>(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [nowTick, setNowTick] = useState(() => Date.now());

  const scrollRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const menuWrapRef = useRef<HTMLDivElement>(null);
  const settingsWrapRef = useRef<HTMLDivElement>(null);
  const renameRef = useRef<HTMLInputElement>(null);

  const active: ChatSession | undefined = useMemo(
    () => sessions.find((s) => s.id === activeId),
    [sessions, activeId],
  );
  const readyModels = useMemo(() => models.filter((m) => m.ready), [models]);
  const selected = useMemo(() => models.find((m) => m.groupId === modelId), [models, modelId]);
  const liveLoaded = ctx.overview?.loaded;
  const busy = !!inflight;
  const streamingHere = !!inflight && inflight.sid === active?.id;

  const orderedSessions = useMemo(
    () => [...sessions].sort((a, b) => b.updatedAt - a.updatedAt),
    [sessions],
  );
  const visibleSessions = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return orderedSessions;
    return orderedSessions.filter((s) => s.title.toLowerCase().includes(q));
  }, [orderedSessions, query]);

  const loadModels = useCallback(async () => {
    try {
      const res = await api.models();
      setModels(res.models);
      const loadedId = ctx.overview?.loaded?.groupId;
      setModelId((prev) => {
        // A manual selection always wins over polling: only repair a missing
        // or invalid selection, never override what the user picked.
        if (prev && res.models.some((m) => m.groupId === prev && m.ready)) return prev;
        if (loadedId && res.models.some((m) => m.groupId === loadedId && m.ready)) return loadedId;
        const first = res.models.find((m) => m.ready);
        return first?.groupId ?? prev;
      });
    } catch {
      /* transient; the overview poll keeps the connection state */
    }
  }, [ctx.overview?.loaded?.groupId]);

  useEffect(() => {
    void loadModels();
    const t = window.setInterval(() => void loadModels(), 6000);
    return () => window.clearInterval(t);
  }, [loadModels]);

  // "Open in chat" from the Model Hub selects a model through this event.
  useEffect(() => {
    const onPick = (e: Event) => {
      const detail = (e as CustomEvent<string>).detail;
      if (typeof detail === "string" && detail) {
        setModelId(detail);
        localStorage.setItem(MODEL_KEY, detail);
        setModelMenu(false);
      }
    };
    window.addEventListener("meowai-model-select", onPick);
    return () => window.removeEventListener("meowai-model-select", onPick);
  }, []);

  useEffect(() => {
    if (modelId) localStorage.setItem(MODEL_KEY, modelId);
  }, [modelId]);

  // Follow models that become live elsewhere (Model Hub, another client, the
  // API). Only a *change* of the loaded model moves the switcher: simply
  // keeping an older model resident must never undo the user's own pick.
  const loadedId = ctx.overview?.loaded?.groupId ?? null;
  const seenLoadedRef = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    const seen = seenLoadedRef.current;
    seenLoadedRef.current = loadedId;
    if (seen === undefined) {
      // First observation: adopt the already-live model only when there is no
      // remembered choice yet.
      if (loadedId && !modelId) setModelId(loadedId);
      return;
    }
    if (loadedId && loadedId !== seen) setModelId(loadedId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadedId]);

  useEffect(() => {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    } catch {
      /* ignore quota errors */
    }
  }, [settings]);

  // Load the tools the agent may call (internet, browser, computer, MCP).
  // The Extensions page dispatches `meowai-tools-changed` when tools are toggled.
  useEffect(() => {
    let alive = true;
    const load = () => {
      api
        .tools()
        .then((r) => {
          if (alive) setTools(r.tools);
        })
        .catch(() => undefined);
    };
    load();
    window.addEventListener("meowai-tools-changed", load);
    const t = window.setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, 15000);
    return () => {
      alive = false;
      window.clearInterval(t);
      window.removeEventListener("meowai-tools-changed", load);
    };
  }, []);

  // Live counters while a reply is streaming.
  useEffect(() => {
    if (!live.pending) return;
    const t = window.setInterval(() => setNowTick(Date.now()), 250);
    return () => window.clearInterval(t);
  }, [live.pending]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [active?.messages, active?.id, streamingHere, live.pending]);

  useEffect(() => {
    if (!renamingId) return;
    const focus = () => {
      renameRef.current?.focus();
      renameRef.current?.select();
    };
    focus();
    // Some webviews (Tauri/WKWebView) attach the value after paint; retry
    // once on the next frame and once after the click settles.
    const raf = window.requestAnimationFrame(focus);
    const timer = window.setTimeout(focus, 40);
    return () => {
      window.cancelAnimationFrame(raf);
      window.clearTimeout(timer);
    };
  }, [renamingId]);

  // Dismiss popovers on outside click.
  useEffect(() => {
    if (!modelMenu && !settingsOpen) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (modelMenu && menuWrapRef.current && !menuWrapRef.current.contains(t)) setModelMenu(false);
      if (settingsOpen && settingsWrapRef.current && !settingsWrapRef.current.contains(t)) setSettingsOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setModelMenu(false);
        setSettingsOpen(false);
        setRenamingId(null);
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [modelMenu, settingsOpen]);

  const autoGrow = (el: HTMLTextAreaElement) => {
    el.style.height = "auto";
    el.style.height = `${Math.min(180, el.scrollHeight)}px`;
  };

  const pickModel = (id: string) => {
    setModelId(id);
    localStorage.setItem(MODEL_KEY, id);
    setModelMenu(false);
  };

  const eject = async () => {
    setEjecting(true);
    try {
      const res = await api.unload();
      if (res.unloaded === false) {
        ctx.toast(res.note || "The model is still answering a request — try again when it finishes.", "bad");
      } else {
        ctx.toast("Model unloaded — memory freed.", "ok");
      }
      void ctx.refresh();
    } catch (e) {
      ctx.toast(errText(e), "bad");
    } finally {
      setEjecting(false);
    }
  };

  const stop = () => {
    getInflight()?.abort.abort();
  };

  /**
   * Runs a completion for an already-appended pending assistant message.
   * `wire` is the full message list to send (ends with the user's message).
   * When Agent tools are enabled, the model may call MeowAI's built-in
   * internet / browser / computer tools and any enabled MCP tools, across up
   * to MAX_TOOL_ROUNDS rounds, before writing its final answer.
   */
  useEffect(() => {
    let alive = true;
    api
      .voices()
      .then((v) => {
        if (!alive) return;
        setVoices(v.voices ?? []);
        setTtsReady(!!v.tts);
        setWhisperReady(!!v.whisper?.installed);
      })
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, []);

  // Stop audio / dictation when leaving the page.
  useEffect(
    () => () => {
      try {
        recogRef.current?.abort?.();
      } catch {
        /* ignore */
      }
      try {
        audioRef.current?.pause();
      } catch {
        /* ignore */
      }
      try {
        speechAbortRef.current?.abort();
      } catch {
        /* ignore */
      }
      speechAbortRef.current = null;
      try {
        void speechCtxRef.current?.close();
      } catch {
        /* ignore */
      }
      speechCtxRef.current = null;
      try {
        window.speechSynthesis?.cancel();
      } catch {
        /* ignore */
      }
    },
    [],
  );

  const runCompletion = useCallback(
    async (
      sid: string,
      assistantId: string,
      wire: ChatMessage[],
      targetModelId: string,
      cfg: ChatSettings,
      retry = 0,
    ): Promise<void> => {
      const abort = new AbortController();
      setInflight({ sid, assistantId, abort });
      const metaName =
        (() => { const m = models.find((x) => x.groupId === targetModelId); return m ? modelLabel(m) : ctx.overview?.loaded?.displayName ?? "local model"; })();
      let phase = "Preparing…";
      const baseStarted = Date.now();
      setLive({ pending: true, phase, startedAt: baseStarted, modelId: targetModelId, textLen: 0 });
      setNowTick(baseStarted);
      setNotice(null);

      let content = "";
      let reasoning = "";
      const toolCalls: ChatToolCall[] = [];
      let firstTokenMs: number | null = null;
      let promptTokens: number | undefined;
      let completionTokens: number | undefined;
      let loadMs = 0;
      let genStart = baseStarted;
      let flushTimer: number | null = null;
      let dirty = false;
      let finished = false;

      const setPhase = (p: string) => {
        if (p === phase) return;
        phase = p;
        setLive({ phase: p });
      };

      const cancelFlush = () => {
        if (flushTimer !== null) {
          window.clearTimeout(flushTimer);
          flushTimer = null;
        }
        dirty = false;
      };

      const snapshot = (pending: boolean) => ({
        content,
        reasoning: reasoning || undefined,
        toolCalls: toolCalls.length ? toolCalls.map((tc) => ({ ...tc })) : undefined,
        pending,
      });

      const flush = (persist = false) => {
        cancelFlush();
        // A timer that fires after the stream resolved must never resurrect
        // `pending: true` on a finished message.
        if (finished) return;
        patchMessage(sid, assistantId, (m) => ({ ...m, ...snapshot(true) }), { persist });
      };

      const flushSoon = () => {
        dirty = true;
        if (flushTimer !== null) return;
        flushTimer = window.setTimeout(() => {
          flushTimer = null;
          if (dirty) flush(false);
        }, 60);
      };

      // Only advertise tools the daemon actually has enabled. When the user
      // turns Agent tools off (or there are none), this is a plain chat call.
      const agentOn = cfg.agent && tools.length > 0;
      const toolSchemas = agentOn
        ? tools.map((t) => ({
            type: "function" as const,
            function: {
              name: t.name,
              description: `${t.title ? `${t.title}: ` : ""}${t.description}`.slice(0, 1024),
              parameters: t.parameters && Object.keys(t.parameters).length ? t.parameters : { type: "object", properties: {} },
            },
          }))
        : undefined;
      const systemPrompt = [cfg.system.trim(), agentOn ? AGENT_SYSTEM : ""].filter(Boolean).join("\n\n");
      const MAX_TOOL_ROUNDS = 5;
      const MAX_CALLS_PER_ROUND = 4;
      /** OpenAI-format assistant tool_call + tool result messages built this turn. */
      const toolTranscript: unknown[] = [];
      /** Exact tool+arguments already executed this turn → never run twice. */
      const seenToolCalls = new Map<string, number>();
      let hitRoundLimit = false;

      try {
        // Load on demand. The daemon unloads any previous model itself.
        const prevLoaded = ctx.overview?.loaded;
        const wantCtx = cfg.contextSize > 0 ? cfg.contextSize : undefined;
        let loadedNow: LoadedInfo | null = prevLoaded && prevLoaded.groupId === targetModelId ? prevLoaded : null;
        // Reload (once per distinct request) when the user asks for a context
        // window different from the one the model is currently running with.
        const appliedKey = loadedNow ? `${targetModelId}:${wantCtx ?? "auto"}:${loadedNow.contextSize}` : "";
        const ctxMismatch = !!loadedNow && !!wantCtx && loadedNow.contextSize !== wantCtx && ctxAppliedRef.current !== appliedKey;
        if (!loadedNow || ctxMismatch) {
          setPhase(ctxMismatch ? "Resizing context…" : "Loading model…");
          const t0 = Date.now();
          const res = await api.load(targetModelId, wantCtx);
          loadMs = Date.now() - t0;
          loadedNow = res.loaded ?? null;
          if (wantCtx && loadedNow) ctxAppliedRef.current = `${targetModelId}:${wantCtx}:${loadedNow.contextSize}`;
          void ctx.refresh();
        }
        // Images / video frames need a multimodal projector (`--mmproj`) on the
        // running llama-server. Tell the user exactly how to enable it instead
        // of letting the engine reject the request opaquely.
        const wantsVision = wire.some(
          (m) => (m.attachments?.length ?? 0) > 0 || (m.videos?.length ?? 0) > 0,
        );
        if (wantsVision && !cfg.vision) {
          throw new Error(
            "Images and video frames are turned off in Chat settings. Open Chat settings and enable Vision to send media to a vision model.",
          );
        }
        if (wantsVision && !loadedNow?.vision) {
          ctx.openModel();
          throw new Error(
            "Images and video need a vision projector. On the Model Hub page, click “Add vision” for this model (downloads its mmproj file), then send again.",
          );
        }
        // Context Streaming Engine: keep each request inside the active model
        // window on this machine and page older turns out of the RAM context.
        // Nothing is deleted: the full conversation stays on disk in
        // ~/.meowai/context and the most relevant passages are recalled.
        const activeCtx = loadedNow?.contextSize ?? 32_768;
        const replyReserve = Math.min(cfg.maxTokens, Math.max(256, Math.floor(activeCtx * 0.40)));
        const promptBudget = Math.max(1024, activeCtx - replyReserve - 512);
        const lastUserMsg = [...wire].reverse().find((m) => m.role === "user");
        const pagerQuery = [lastUserMsg?.content ?? "", ...(lastUserMsg?.files?.map((f) => f.name) ?? [])].join(" ");
        const pagedTurn = pageConversation({
          key: sid,
          messages: wire,
          query: pagerQuery,
          budgetTokens: promptBudget,
          logicalLimit: cfg.memoryTokens,
          enabled: cfg.contextStreaming,
          onGraph: (snapshot) => persistGraph(sid, snapshot),
        });
        const wireForModel = pagedTurn.messages;
        const pagerStats = pagedTurn.stats;
        genStart = Date.now();

        for (let round = 0; round <= MAX_TOOL_ROUNDS; round++) {
          if (abort.signal.aborted) break;
          // Each round gets a fresh reply buffer; earlier rounds only live in
          // `toolCalls` / `toolTranscript`, so the final content is the answer.
          content = "";
          const roundCalls: ChatToolCall[] = [];
          genStart = Date.now();
          setPhase(cfg.thinking ? "Thinking…" : "Waiting for the model…");
          setLive({ textLen: reasoning.length });

          await streamChat(
            targetModelId,
            wireForModel,
            abort.signal,
            {
              onReasoning: (t) => {
                if (firstTokenMs === null) firstTokenMs = Date.now() - genStart;
                reasoning += t;
                setPhase(cfg.thinking && !content ? "Thinking…" : content ? "Writing reply…" : "Waiting for the model…");
                setLive({ textLen: content.length + reasoning.length });
                flushSoon();
              },
              onDelta: (t) => {
                if (firstTokenMs === null) firstTokenMs = Date.now() - genStart;
                content += t;
                setPhase("Writing reply…");
                setLive({ textLen: content.length + reasoning.length });
                flushSoon();
              },
              onUsage: (u) => {
                if (typeof u.promptTokens === "number") promptTokens = u.promptTokens;
                if (typeof u.completionTokens === "number") completionTokens = (completionTokens ?? 0) + u.completionTokens;
              },
              onToolCalls: (calls) => {
                for (const c of calls) {
                  roundCalls.push({
                    id: c.id,
                    name: c.name || "unknown_tool",
                    arguments: c.arguments || "",
                  });
                }
              },
              onDone: () => undefined,
            },
            {
              maxTokens: agentOn ? Math.max(cfg.maxTokens, 6144) : cfg.maxTokens,
              temperature: cfg.temperature,
              topP: cfg.topP,
              topK: cfg.topK,
              repeatPenalty: cfg.repeatPenalty,
              seed: cfg.seed,
              thinking: cfg.thinking,
              system: [systemPrompt, pagedTurn.memoryNote].filter(Boolean).join("\n\n") || undefined,
              tools: toolSchemas,
              extraMessages: toolTranscript.length ? [...toolTranscript] : undefined,
            },
          );

          cancelFlush();
          if (abort.signal.aborted) break;

          if (roundCalls.length === 0 || !agentOn) break;

          // Answer every tool call the model asked for (OpenAI protocol). Past
          // the round budget we do not execute more tools: we answer those
          // calls with a budget note and then run one tools-off wrap-up round
          // so the user still gets a clear answer instead of an error.
          const callEntries: ChatToolCall[] = roundCalls.map((c, i) => ({
            id: c.id || `call_${Date.now().toString(36)}_${round}_${i}`,
            name: c.name,
            arguments: c.arguments || "{}",
            pending: true,
          }));

          if (round === MAX_TOOL_ROUNDS) {
            hitRoundLimit = true;
            toolTranscript.push({
              role: "assistant",
              content: "",
              tool_calls: callEntries.map((tc) => ({
                id: tc.id,
                type: "function",
                function: { name: tc.name, arguments: tc.arguments || "{}" },
              })),
            });
            for (const tc of callEntries) {
              toolTranscript.push({
                role: "tool",
                tool_call_id: tc.id,
                content: JSON.stringify({
                  note: "Tool budget for this turn is exhausted — tools are now paused. Write the final answer using the information already gathered above.",
                }),
              });
            }
            break;
          }

          toolCalls.push(...callEntries);
          patchMessage(sid, assistantId, (m) => ({ ...m, ...snapshot(true) }), { persist: true });
          toolTranscript.push({
            role: "assistant",
            content: "",
            tool_calls: callEntries.map((tc) => ({
              id: tc.id,
              type: "function",
              function: { name: tc.name, arguments: tc.arguments || "{}" },
            })),
          });

          let executed = 0;
          let skipped = 0;
          for (let ci = 0; ci < callEntries.length; ci++) {
            const tc = callEntries[ci];
            if (abort.signal.aborted) break;
            const key = `${tc.name}:${(tc.arguments || "{}").trim()}`;
            let outputJson: string;
            if (ci >= MAX_CALLS_PER_ROUND) {
              // Too many parallel calls this round — answer it with a note.
              outputJson = JSON.stringify({
                error: `Skipped: at most ${MAX_CALLS_PER_ROUND} tool calls run per round.`,
              });
              tc.pending = false;
              tc.durationMs = 0;
              tc.output = outputJson;
              skipped++;
            } else if (seenToolCalls.has(key)) {
              // Exact repeat (e.g. fetching the same URL twice): don't hit the
              // network again; tell the model to reuse the earlier result.
              outputJson = JSON.stringify({
                note: "Duplicate call skipped — reuse the earlier result for this tool and arguments.",
              });
              tc.pending = false;
              tc.durationMs = 0;
              tc.output = outputJson;
              skipped++;
              toolTranscript.push({
                role: "tool",
                tool_call_id: tc.id,
                content: JSON.stringify({
                  note: `Already called ${tc.name} with these exact arguments earlier in this reply. Reuse that result instead of calling it again.`,
                }),
              });
              patchMessage(sid, assistantId, (m) => ({ ...m, ...snapshot(true) }), { persist: true });
              continue;
            } else {
              setPhase(`Running ${tc.name}…`);
              const t0 = Date.now();
              let errMsg: string | undefined;
              try {
                let input: unknown = {};
                try {
                  input = tc.arguments && tc.arguments.trim() ? JSON.parse(tc.arguments) : {};
                } catch {
                  throw new Error(`Invalid JSON arguments for ${tc.name}: ${(tc.arguments || "").slice(0, 160)}`);
                }
                const res = await api.callTool(tc.name, input);
                if (res.ok) {
                  outputJson = JSON.stringify(res.result ?? null);
                  seenToolCalls.set(key, Date.now());
                } else {
                  errMsg = res.error || `${tc.name} failed`;
                  outputJson = JSON.stringify({ error: errMsg });
                }
              } catch (e) {
                errMsg = errText(e);
                outputJson = JSON.stringify({ error: errMsg });
              }
              tc.pending = false;
              if (abort.signal.aborted) {
                tc.error = errMsg ?? "Stopped before the tool answered.";
                break;
              }
              tc.durationMs = Date.now() - t0;
              tc.output = outputJson;
              if (errMsg) tc.error = errMsg;
              executed++;
            }
            const toolContent = outputJson.length > 40000 ? `${outputJson.slice(0, 40000)}… [truncated]` : outputJson;
            toolTranscript.push({ role: "tool", tool_call_id: tc.id, content: toolContent });
            patchMessage(sid, assistantId, (m) => ({ ...m, ...snapshot(true) }), { persist: true });
          }
          if (abort.signal.aborted) break;
          // Nothing new happened this round (only duplicates / over-cap calls):
          // stop looping and let the forced wrap-up write the answer.
          if (executed === 0 && skipped > 0) {
            hitRoundLimit = true;
            break;
          }
          setPhase("Reading tool results…");
          setLive({ textLen: content.length + reasoning.length });
        }

        // Forced wrap-up: if the model still wanted tools after the round
        // budget (or only repeated calls), run ONE final request with tools
        // disabled so it must answer from what it already gathered.
        let wrapUpErr: string | undefined;
        if (hitRoundLimit && !abort.signal.aborted) {
          setPhase("Writing final answer (tools paused)…");
          const wrapStart = Date.now();
          genStart = wrapStart;
          content = "";
          try {
            await streamChat(
              targetModelId,
              wireForModel,
              abort.signal,
              {
                onReasoning: (t) => {
                  reasoning += t;
                  setLive({ textLen: reasoning.length });
                  flushSoon();
                },
                onDelta: (t) => {
                  if (firstTokenMs === null) firstTokenMs = Date.now() - wrapStart;
                  content += t;
                  setLive({ textLen: content.length + reasoning.length });
                  flushSoon();
                },
                onUsage: (u) => {
                  if (typeof u.promptTokens === "number") promptTokens = u.promptTokens;
                  if (typeof u.completionTokens === "number") completionTokens = (completionTokens ?? 0) + u.completionTokens;
                },
                onDone: () => undefined,
              },
              {
                maxTokens: agentOn ? Math.max(cfg.maxTokens, 6144) : cfg.maxTokens,
                temperature: cfg.temperature,
                topP: cfg.topP,
                topK: cfg.topK,
                repeatPenalty: cfg.repeatPenalty,
                seed: cfg.seed,
                thinking: cfg.thinking,
                system: [
                  systemPrompt,
                  pagedTurn.memoryNote,
                  "The tool budget for this reply is exhausted and tools are now PAUSED. Do NOT request or describe further tool calls. Write the final answer now using only the information already gathered in the tool results above; if something could not be verified, say so briefly and answer with what you have.",
                ]
                  .filter(Boolean)
                  .join("\n\n"),
                extraMessages: toolTranscript.length ? [...toolTranscript] : undefined,
              },
            );
            cancelFlush();
            if (content.trim().length > 0) hitRoundLimit = false;
          } catch (wrapErr) {
            if (flushTimer !== null) window.clearTimeout(flushTimer);
            if (wrapErr instanceof NetworkDropError && !abort.signal.aborted) throw wrapErr;
            if (!abort.signal.aborted) wrapUpErr = errText(wrapErr).slice(0, 160);
            /* aborted or failed wrap-up: the error path below reports it */
          }
        }

        cancelFlush();
        finished = true;
        if (abort.signal.aborted) {
          // Keep whatever streamed / ran in before Stop was pressed.
          patchMessage(sid, assistantId, (m) => ({
            ...m,
            ...snapshot(false),
            pending: false,
            stopped: true,
            model: metaName,
          }));
          return;
        }
        const durationMs = Math.max(0, Date.now() - genStart);
        const estOut = completionTokens ?? estTokens(content.length + reasoning.length);
        if (completionTokens === undefined && estOut > 0) completionTokens = estOut;
        // Generation speed is measured over the decode window only: prompt
        // evaluation (time to first token) is reported separately, and model
        // load time is not part of `durationMs`.
        const decodeMs = Math.max(0, durationMs - (firstTokenMs ?? 0));
        const tokPerSec =
          decodeMs >= 50 && estOut > 0
            ? estOut / (decodeMs / 1000)
            : durationMs > 0 && estOut > 0
              ? estOut / (durationMs / 1000)
              : undefined;
        const errorNote = hitRoundLimit
          ? `The model used its ${MAX_TOOL_ROUNDS}-round tool budget and the forced wrap-up reply came back empty${wrapUpErr ? ` (${wrapUpErr})` : ""}. Try a more specific request, turn Agent tools off, or raise max reply tokens.`
          : undefined;

        patchMessage(
          sid,
          assistantId,
          (m) => ({
            ...m,
            ...snapshot(false),
            pending: false,
            model: metaName,
            error: errorNote ?? m.error,
            stats: {
              promptTokens,
              completionTokens,
              durationMs: durationMs + loadMs,
              tokPerSec,
              firstTokenMs: firstTokenMs ?? undefined,
            },
            pager: pagerStats,
          }),
          { persist: true },
        );
        if (cfg.autoRead && content.trim() && !errorNote) {
          const speakText = content;
          window.setTimeout(() => void speakNowRef.current?.(speakText, assistantId), 120);
        }
      } catch (e) {
        if (flushTimer !== null) window.clearTimeout(flushTimer);
        if (abort.signal.aborted) {
          // Keep whatever streamed in before the Stop was pressed.
          patchMessage(sid, assistantId, (m) => ({
            ...m,
            ...snapshot(false),
            pending: false,
            stopped: true,
            model: metaName,
          }));
        } else {
          // The local engine dropped the stream (model unloaded/restarted or
          // llama-server died). Reload it and rerun the turn once so a normal
          // chat never dies with a raw "Load failed".
          if (e instanceof NetworkDropError && retry === 0) {
            setPhase("Reconnecting to the local engine…");
            ctx.toast("Engine disconnected — reloading the model and retrying once…", "ok");
            let reloaded = false;
            try {
              await api.unload().catch(() => undefined);
              await api.load(targetModelId, cfg.contextSize > 0 ? cfg.contextSize : undefined);
              reloaded = true;
            } catch {
              reloaded = false;
            }
            if (reloaded) {
              await runCompletion(sid, assistantId, wire, targetModelId, cfg, 1);
              return;
            }
          }
          let msg = errText(e);
          if (e instanceof NetworkDropError) {
            msg = `${msg} Send the message again to reload and continue.`;
          }
          if (/exceed\w*\b.{0,60}\bcontext|context\s+(size|window|length)/i.test(msg)) {
            const actual = ctx.overview?.loaded?.contextSize;
            msg = `This conversation is larger than the model's context window${actual ? ` (${actual.toLocaleString()} tokens)` : ""}. Raise “Context window” in Chat settings (for example 32,768 or 65,536) or start a new chat — MeowAI will reload the model with the bigger window.`;
          }
          patchMessage(sid, assistantId, (m) => ({
            ...m,
            ...snapshot(false),
            pending: false,
            error: msg,
            model: metaName,
          }));
          ctx.toast(`No reply: ${msg}`, "bad");
        }
      } finally {
        setInflight(null);
        setLive({ pending: false, phase: "", textLen: 0 });
        void ctx.refresh();
      }
    },
    [ctx, models, tools],
  );

  const addFiles = async (list: FileList | File[]) => {
    const incoming = Array.from(list);
    if (!incoming.length) return;
    setReadingFiles(true);
    const nextFiles = [...pendingFiles];
    const nextImages = [...pendingImages];
    const nextVideos = [...pendingVideos];
    const problems: string[] = [];
    let trimmed = 0;
    const skip = (why: string) => problems.push(why);
    const pushText = (name: string, size: number, raw: string, truncated = false) => {
      let text = raw;
      let wasTrimmed = truncated;
      if (text.length > MAX_ATTACH_CHARS) {
        text = text.slice(0, MAX_ATTACH_CHARS);
        wasTrimmed = true;
      }
      const used = nextFiles.reduce((n, x) => n + x.text.length, 0);
      if (used + text.length > ATTACH_TOTAL_CHARS) {
        text = text.slice(0, Math.max(0, ATTACH_TOTAL_CHARS - used));
        wasTrimmed = true;
      }
      if (!text.trim()) {
        skip(`${name}: nothing left to attach after the size cap`);
        return;
      }
      if (wasTrimmed) trimmed++;
      nextFiles.push({ name, size, text, truncated: wasTrimmed });
    };
    for (const f of incoming) {
      const kind = mediaKind(f);
      if (kind === "skip") {
        skip(`${f.name}: unsupported type (documents, code, CSV/JSON, PDF, DOCX, images and mp4/webm/mov video are supported)`);
        continue;
      }
      try {
        if (kind === "image") {
          if (nextImages.length >= MAX_IMAGES) {
            skip(`${f.name}: up to ${MAX_IMAGES} images per message`);
            continue;
          }
          if (f.size > MAX_IMAGE_BYTES) {
            skip(`${f.name}: image is over ${formatBytes(MAX_IMAGE_BYTES)}`);
            continue;
          }
          const raw = await readDataUrl(f);
          const dataUrl = await shrinkImage(raw, 1024, 0.84);
          nextImages.push({ name: f.name, mime: f.type || "image/jpeg", dataUrl });
        } else if (kind === "video") {
          if (nextVideos.length >= MAX_VIDEOS) {
            skip(`${f.name}: up to ${MAX_VIDEOS} videos per message`);
            continue;
          }
          if (f.size > MAX_VIDEO_BYTES) {
            skip(`${f.name}: video is over ${formatBytes(MAX_VIDEO_BYTES)}`);
            continue;
          }
          const grab = await grabVideoFrames(f);
          if (!grab.frames.length) {
            skip(`${f.name}: could not read frames from that video`);
            continue;
          }
          nextVideos.push({
            name: f.name,
            size: f.size,
            frames: grab.frames.length,
            durationSec: grab.durationSec,
            poster: grab.poster,
            frameData: grab.frames,
          });
        } else {
          // Documents: text/Markdown/code/CSV/JSON, PDF (text layer) and DOCX.
          if (nextFiles.length >= MAX_ATTACH_FILES) {
            skip(`${f.name}: up to ${MAX_ATTACH_FILES} documents per message`);
            continue;
          }
          const limit = kind === "text" ? MAX_ATTACH_BYTES : MAX_DOC_BYTES;
          if (f.size > limit) {
            skip(`${f.name}: document is over ${formatBytes(limit)}`);
            continue;
          }
          if (kind === "pdf") {
            const text = await extractPdfText(f);
            if (!text.trim()) {
              skip(`${f.name}: no selectable text found (scanned PDFs need OCR, which isn't built in)`);
              continue;
            }
            pushText(f.name, f.size, text, true);
          } else if (kind === "docx") {
            const text = await extractDocxText(f);
            if (!text.trim()) {
              skip(`${f.name}: no text found in that DOCX`);
              continue;
            }
            pushText(f.name, f.size, text, true);
          } else {
            let text = await f.text();
            if (!text.trim() || text.includes("\u0000")) {
              skip(`${f.name}: not readable as text`);
              continue;
            }
            pushText(f.name, f.size, text);
          }
        }
      } catch (e) {
        skip(`${f.name}: ${e instanceof Error ? e.message : "could not read"}`);
      }
    }
    setPendingFiles(nextFiles);
    setPendingImages(nextImages);
    setPendingVideos(nextVideos);
    setReadingFiles(false);
    if (fileRef.current) fileRef.current.value = "";
    if (problems.length) {
      const extra = problems.length > 2 ? ` (+${problems.length - 2} more)` : "";
      ctx.toast(`Skipped — ${problems.slice(0, 2).join("; ")}${extra}`, "info");
    }
    if (trimmed) ctx.toast(`${trimmed} file${trimmed === 1 ? " was" : "s were"} trimmed to stay in this browser — long files still get their most relevant passages.`, "info");
  };

  const send = (preset?: string) => {
    if (getInflight()) return;
    if (listening) stopDictation(true);
    const text = (preset ?? input).trim();
    if (!text) {
      setNotice("Type a message first.");
      taRef.current?.focus();
      return;
    }
    if (!modelId || !selected) {
      ctx.toast(readyModels.length ? "Pick a model in the selector above the chat." : "Download a model first — opening the Model Hub.", readyModels.length ? "info" : "info");
      if (!readyModels.length) ctx.openModel();
      return;
    }
    if (!selected.ready) {
      ctx.toast("That model isn't fully downloaded yet — opening the Model Hub.", "info");
      ctx.openModel();
      return;
    }
    setNotice(null);

    let session = active;
    if (!session) session = createSession(titleFrom(text));
    if (session.messages.length === 0) renameSession(session.id, titleFrom(text));

    const now = Date.now();
    const userMsg: ChatMessage = {
      id: `u_${now}_${Math.random().toString(36).slice(2, 7)}`,
      role: "user",
      content: text,
      createdAt: now,
      ...(pendingFiles.length ? { files: pendingFiles } : {}),
      ...(pendingImages.length ? { attachments: pendingImages } : {}),
      ...(pendingVideos.length ? { videos: pendingVideos } : {}),
    };
    const assistantId = `a_${now}_${Math.random().toString(36).slice(2, 7)}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      pending: true,
      model: modelLabel(selected),
      createdAt: now,
    };
    const wire = [...session.messages, userMsg];
    appendMessages(session.id, [userMsg, assistantMsg]);
    setInput("");
    setInterim("");
    setListening(false);
    dictBaseRef.current = "";
    dictFinalRef.current = "";
    if (pendingFiles.length) setPendingFiles([]);
    if (pendingImages.length) setPendingImages([]);
    if (pendingVideos.length) setPendingVideos([]);
    if (taRef.current) taRef.current.style.height = "auto";
    void runCompletion(session.id, assistantId, wire, modelId, settings);
    window.setTimeout(() => taRef.current?.focus(), 0);
  };

  const regenerate = (m: ChatMessage) => {
    if (getInflight() || !active) return;
    if (!modelId || !selected?.ready) {
      ctx.toast("Select a ready model first.", "info");
      return;
    }
    const msgs = active.messages;
    const idx = msgs.findIndex((x) => x.id === m.id);
    if (idx < 0) return;
    // Find the user message that prompted this assistant reply.
    let userIdx = -1;
    for (let i = idx - 1; i >= 0; i--) {
      if (msgs[i].role === "user") {
        userIdx = i;
        break;
      }
    }
    if (userIdx < 0) return;
    const wire = msgs.slice(0, userIdx + 1);
    const now = Date.now();
    const assistantId = `a_${now}_${Math.random().toString(36).slice(2, 7)}`;
    dropFromMessage(active.id, m.id);
    appendMessages(active.id, [{ id: assistantId, role: "assistant", content: "", pending: true, model: modelLabel(selected), createdAt: now }]);
    void runCompletion(active.id, assistantId, wire, modelId, settings);
  };

  /** Edit a previous user message, drop everything after it, and ask again. */
  const resendEdited = (m: ChatMessage) => {
    if (getInflight() || !active) return;
    const text = (editingMsg?.id === m.id ? editingMsg.text : "").trim();
    if (!text) return;
    if (!modelId || !selected?.ready) {
      ctx.toast("Select a ready model first.", "info");
      return;
    }
    const msgs = active.messages;
    const idx = msgs.findIndex((x) => x.id === m.id);
    if (idx < 0) return;
    const updated: ChatMessage = { ...m, content: text };
    const wire = [...msgs.slice(0, idx), updated];
    const now = Date.now();
    const assistantId = `a_${now}_${Math.random().toString(36).slice(2, 7)}`;
    dropFromMessage(active.id, m.id);
    appendMessages(active.id, [
      updated,
      { id: assistantId, role: "assistant", content: "", pending: true, model: modelLabel(selected), createdAt: now },
    ]);
    setEditingMsg(null);
    void runCompletion(active.id, assistantId, wire, modelId, settings);
  };

  /** Copy a whole chat into a fresh session (LM Studio-style Duplicate). */
  const duplicateSession = (s: ChatSession) => {
    const now = Date.now();
    const copy = createSession(`${s.title.slice(0, 72)} (copy)`);
    const msgs = s.messages.map((x) => ({ ...x, id: uid(x.role === "user" ? "u" : "a"), pending: false, createdAt: now }));
    if (msgs.length) appendMessages(copy.id, msgs);
    ctx.toast("Chat duplicated.", "ok");
  };

  /** Download the conversation as a Markdown file. */
  const exportChat = (s: ChatSession) => {
    const lines: string[] = [`# ${s.title}`, "", `_Exported from MeowAI · ${new Date().toLocaleString()}_`, ""];
    for (const m of s.messages) {
      if (m.role === "user") {
        lines.push("## You", "", m.content, "");
        for (const f of m.files ?? []) lines.push(`- Attached: \`${f.name}\` (${formatBytes(f.size)}${f.truncated ? ", trimmed" : ""})`);
        for (const a of m.attachments ?? []) lines.push(`- Image: \`${a.name}\`${a.note ? ` (${a.note})` : ""}`);
        for (const v of m.videos ?? []) {
          lines.push(`- Video: \`${v.name}\` (${v.frames} frame${v.frames === 1 ? "" : "s"}${v.durationSec ? `, ${v.durationSec.toFixed(1)}s` : ""})`);
        }
        if (m.files?.length || m.attachments?.length || m.videos?.length) lines.push("");
      } else {
        lines.push(`## MeowAI${m.model ? ` · ${m.model}` : ""}`, "");
        for (const tc of m.toolCalls ?? []) {
          lines.push(`> Tool call \`${tc.name}\` — ${tc.error ? `error: ${tc.error}` : "ok"}`);
        }
        if (m.toolCalls?.length) lines.push("");
        if (m.reasoning) {
          lines.push("<details><summary>Thought process</summary>", "", m.reasoning, "", "</details>", "");
        }
        lines.push(m.content || "_(no reply)_", "");
        if (m.error) lines.push(`> Error: ${m.error}`, "");
        if (m.stopped) lines.push("_Stopped by user._", "");
      }
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safe = s.title.replace(/[^\w\- ]+/g, "").trim().slice(0, 48) || "meowai-chat";
    a.href = url;
    a.download = `${safe}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
    ctx.toast("Chat exported as Markdown.", "ok");
  };

  const startNewChat = () => {
    if (listening) stopDictation(true);
    if (active && active.messages.length === 0) {
      taRef.current?.focus();
      return;
    }
    createSession();
    window.setTimeout(() => taRef.current?.focus(), 0);
  };

  const selectSession = (id: string) => {
    if (renamingId) return;
    if (listening && id !== activeId) stopDictation(true);
    setActiveSession(id);
  };

  const removeSession = (s: ChatSession) => {
    if (getInflight()?.sid === s.id) {
      ctx.toast("Stop the reply before deleting this chat.", "info");
      return;
    }
    setConfirmRemove(s);
  };

  const confirmRemoveSession = () => {
    const s = confirmRemove;
    if (!s) return;
    setConfirmRemove(null);
    deleteSession(s.id);
    ctx.toast(s.messages.length ? "Chat deleted." : "Empty chat removed.", "ok");
  };

  const commitRename = (id: string) => {
    const clean = draftTitle.replace(/\s+/g, " ").trim();
    if (clean) renameSession(id, clean);
    setRenamingId(null);
    setDraftTitle("");
  };

  const beginRename = (s: ChatSession) => {
    setRenamingId(s.id);
    setDraftTitle(s.title);
  };

  const stopSpeaking = useCallback(() => {
    try {
      speechAbortRef.current?.abort();
    } catch {
      /* ignore */
    }
    speechAbortRef.current = null;
    try {
      void speechCtxRef.current?.close();
    } catch {
      /* ignore */
    }
    speechCtxRef.current = null;
    if (audioRef.current) {
      try {
        audioRef.current.pause();
      } catch {
        /* ignore */
      }
      audioRef.current = null;
    }
    try {
      window.speechSynthesis?.cancel();
    } catch {
      /* ignore */
    }
    speechIdRef.current = null;
    setSpeakingId(null);
  }, []);

  /** Fallback when the daemon TTS (macOS `say`) is unavailable: browser speech synthesis. */
  const browserSpeak = useCallback(
    (text: string, id: string) => {
      if (!("speechSynthesis" in window)) {
        ctx.toast("Voice playback isn't available in this browser.", "info");
        if (speechIdRef.current === id) {
          speechIdRef.current = null;
          setSpeakingId(null);
        }
        return;
      }
      const u = new SpeechSynthesisUtterance(text.slice(0, 12000));
      u.lang = "en-US";
      u.rate = Math.min(2, Math.max(0.5, settings.voiceRate / 185));
      u.onend = () => {
        if (speechIdRef.current === id) {
          speechIdRef.current = null;
          setSpeakingId(null);
        }
      };
      u.onerror = () => {
        if (speechIdRef.current === id) {
          speechIdRef.current = null;
          setSpeakingId(null);
        }
      };
      try {
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(u);
      } catch {
        if (speechIdRef.current === id) {
          speechIdRef.current = null;
          setSpeakingId(null);
        }
      }
    },
    [ctx, settings.voiceRate],
  );

  const speakNow = useCallback(
    async (raw: string, id: string) => {
      if (speechIdRef.current === id) {
        stopSpeaking();
        return;
      }
      stopSpeaking();
      const text = plainForSpeech(raw);
      if (!text) {
        ctx.toast("Nothing to read aloud in this reply.", "info");
        return;
      }
      speechIdRef.current = id;
      setSpeakingId(id);
      if (!ttsReady) {
        browserSpeak(text, id);
        return;
      }
      const ac = new AbortController();
      speechAbortRef.current = ac;
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtor) {
        speechAbortRef.current = null;
        browserSpeak(text, id);
        return;
      }
      let audioCtx: AudioContext;
      try {
        audioCtx = new AudioCtor();
      } catch {
        speechAbortRef.current = null;
        browserSpeak(text, id);
        return;
      }
      speechCtxRef.current = audioCtx;
      // Autoplay policy: resume immediately (the Read aloud click is a gesture;
      // auto-read is allowed in the desktop webview).
      if (audioCtx.state === "suspended") void audioCtx.resume().catch(() => undefined);
      let nextTime = 0;
      let sources = 0;
      const schedule = (pcm: Int16Array, sampleRate: number) => {
        if (pcm.length === 0) return;
        if (speechIdRef.current !== id || speechAbortRef.current !== ac) return;
        if (audioCtx.state === "suspended") void audioCtx.resume().catch(() => undefined);
        const rate = sampleRate > 0 ? sampleRate : 22050;
        const buf = audioCtx.createBuffer(1, pcm.length, rate);
        const ch = buf.getChannelData(0);
        for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
        const src = audioCtx.createBufferSource();
        src.buffer = buf;
        src.connect(audioCtx.destination);
        const now = audioCtx.currentTime;
        // Small lead keeps consecutive chunks gapless even when synthesis is
        // slower than realtime; playback still starts as soon as the first
        // ~0.5 s of PCM arrives.
        if (nextTime < now + 0.05) nextTime = now + 0.05;
        src.start(nextTime);
        nextTime += buf.duration;
        sources++;
      };
      const finish = () => {
        if (speechIdRef.current !== id || speechAbortRef.current !== ac) return;
        const waitMs = Math.max(0, (nextTime - audioCtx.currentTime) * 1000 + 80);
        window.setTimeout(() => {
          if (speechAbortRef.current !== ac) return;
          speechAbortRef.current = null;
          if (speechCtxRef.current === audioCtx) speechCtxRef.current = null;
          void audioCtx.close().catch(() => undefined);
          if (speechIdRef.current === id) {
            speechIdRef.current = null;
            setSpeakingId(null);
          }
        }, waitMs);
      };
      try {
        await streamSpeech(text, settings.voice || undefined, settings.voiceRate, ac.signal, schedule);
        if (speechAbortRef.current !== ac || speechIdRef.current !== id) return;
        if (sources > 0) {
          finish();
        } else {
          // Server streamed no audio — don't leave the button stuck.
          speechAbortRef.current = null;
          if (speechCtxRef.current === audioCtx) speechCtxRef.current = null;
          void audioCtx.close().catch(() => undefined);
          browserSpeak(text, id);
        }
      } catch {
        if (ac.signal.aborted || speechIdRef.current !== id) return;
        if (sources > 0) {
          finish();
          return;
        }
        speechAbortRef.current = null;
        if (speechCtxRef.current === audioCtx) speechCtxRef.current = null;
        void audioCtx.close().catch(() => undefined);
        browserSpeak(text, id);
      }
    },
    [browserSpeak, ctx, settings.voice, settings.voiceRate, stopSpeaking, ttsReady],
  );

  useEffect(() => {
    speakNowRef.current = speakNow;
  }, [speakNow]);

  /**
   * Stop dictation. `discard` (Send, switching chats) bumps the session id and
   * aborts recognition so no late `onresult` / transcription can put the
   * just-sent words back into the composer. A plain stop keeps pending final
   * words and still transcribes a MediaRecorder clip with whisper.
   */
  const stopDictation = useCallback((discard = false) => {
    if (discard) dictSessionRef.current += 1;
    const rec = recogRef.current;
    recogRef.current = null;
    try {
      if (discard) rec?.abort?.();
      else rec?.stop?.();
    } catch {
      try {
        rec?.abort?.();
      } catch {
        /* ignore */
      }
    }
    const mr = mediaRecRef.current;
    mediaRecRef.current = null;
    try {
      if (mr && mr.state !== "inactive") mr.stop();
    } catch {
      /* ignore */
    }
    if (discard) {
      dictBaseRef.current = "";
      dictFinalRef.current = "";
    }
    setListening(false);
    setInterim("");
  }, []);

  /** Mic button: live dictation via the browser's Speech Recognition, with a MediaRecorder → local whisper fallback. */
  const toggleDictation = useCallback(async () => {
    if (listening) {
      stopDictation(false);
      setNotice(null);
      return;
    }
    if (!selected?.ready) {
      ctx.toast(readyModels.length ? "Pick a ready model first." : "Download a model first — opening the Model Hub.", "info");
      if (!readyModels.length) ctx.openModel();
      return;
    }
    dictBaseRef.current = input;
    dictFinalRef.current = "";
    setInterim("");
    const session = ++dictSessionRef.current;
    const w = window as any;
    const SR: any = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (SR) {
      try {
        const rec = new SR();
        rec.lang = settings.dictationLang;
        rec.continuous = false;
        rec.interimResults = true;
        rec.maxAlternatives = 1;
        rec.onstart = () => {
          if (dictSessionRef.current !== session) return;
          setListening(true);
          setNotice("Listening… speak now. Press the mic again to stop.");
        };
        rec.onresult = (ev: any) => {
          if (dictSessionRef.current !== session) return;
          let fin = "";
          let inter = "";
          for (let i = ev.resultIndex; i < ev.results.length; i++) {
            const r = ev.results[i];
            if (r.isFinal) fin += r[0].transcript;
            else inter += r[0].transcript;
          }
          if (fin) dictFinalRef.current += fin;
          const spoken = (dictFinalRef.current + inter).trim();
          const joined = [dictBaseRef.current.trim(), spoken].filter(Boolean).join(" ");
          setInput(joined);
          setInterim(inter);
          window.setTimeout(() => {
            if (taRef.current) autoGrow(taRef.current);
          }, 0);
        };
        rec.onerror = (ev: any) => {
          if (dictSessionRef.current !== session) return;
          const code = String(ev?.error || "error");
          recogRef.current = null;
          setListening(false);
          setInterim("");
          setNotice(null);
          if (code === "aborted" || code === "no-speech") return;
          ctx.toast(
            `Dictation couldn't start (${code}). ${whisperReady ? "Check microphone permission." : ttsReady ? "Live speech recognition needs the web UI in Chrome or Edge, or a microphone permission on macOS; offline dictation needs whisper-cli." : "Try the web UI in Chrome or Edge."}`,
            "info",
          );
        };
        rec.onend = () => {
          if (dictSessionRef.current !== session) return;
          recogRef.current = null;
          setListening(false);
          setInterim("");
          setNotice((n) => (n && n.startsWith("Listening") ? null : n));
        };
        recogRef.current = rec;
        setListening(true);
        setNotice("Listening… speak now. Press the mic again to stop.");
        rec.start();
        return;
      } catch {
        /* fall through to microphone recording */
      }
    }
    // Fallback: record mic audio and transcribe on-device with whisper-cli via the daemon.
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      ctx.toast("Dictation isn't supported in this browser. Open the web UI in Chrome or Edge for live dictation.", "info");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mime =
        ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m)) || "";
      const mr = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      mediaChunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size) mediaChunksRef.current.push(e.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (dictSessionRef.current !== session) return; // sent / chat switched — drop the clip
        setListening(false);
        setNotice(null);
        const blob = new Blob(mediaChunksRef.current, { type: mime || "audio/webm" });
        if (!blob.size) return;
        try {
          const dataUrl: string = await new Promise((resolve, reject) => {
            const r = new FileReader();
            r.onload = () => resolve(String(r.result || ""));
            r.onerror = () => reject(new Error("could not read the recording"));
            r.readAsDataURL(blob);
          });
          const lang = settings.dictationLang.split("-")[0];
          const res = await api.transcribe(dataUrl, lang);
          if (dictSessionRef.current !== session) return; // superseded while transcribing
          const txt = (res.text || "").trim();
          if (!txt) {
            ctx.toast("No speech was detected in the recording.", "info");
            return;
          }
          setInput((prev) => [prev.trim(), txt].filter(Boolean).join(" "));
          window.setTimeout(() => {
            if (taRef.current) {
              autoGrow(taRef.current);
              taRef.current.focus();
            }
          }, 0);
        } catch (e) {
          if (dictSessionRef.current !== session) return;
          ctx.toast(errText(e), "bad");
        }
      };
      mr.start();
      mediaRecRef.current = mr;
      setListening(true);
      setNotice("Recording… press the mic again to transcribe with whisper.");
    } catch (e) {
      setListening(false);
      setNotice(null);
      ctx.toast(`Microphone unavailable: ${errText(e)}`, "info");
    }
  }, [ctx, input, listening, readyModels, selected, settings.dictationLang, stopDictation, ttsReady, whisperReady]);

  const copyMsg = async (m: ChatMessage) => {
    const ok = await copyText(m.content);
    ctx.toast(ok ? "Copied to clipboard." : "Clipboard unavailable — select the text to copy.", ok ? "ok" : "info");
  };

  // ---- model selector popover content ------------------------------------
  const menuModels = useMemo(() => {
    const q = modelQuery.trim().toLowerCase();
    const list = [...models].sort((a, b) => Number(b.ready) - Number(a.ready));
    if (!q) return list;
    return list.filter(
      (m) => m.name.toLowerCase().includes(q) || (m.repoId ?? "").toLowerCase().includes(q) || (m.quant ?? "").toLowerCase().includes(q),
    );
  }, [models, modelQuery]);

  const liveElapsed = Math.max(0, nowTick - live.startedAt);
  const showWelcome = !active || active.messages.length === 0;

  // ---- render helpers -----------------------------------------------------
  const renderSession = (s: ChatSession) => {
    const isActive = active?.id === s.id;
    const isStreaming = inflight?.sid === s.id;
    const renaming = renamingId === s.id;
    return (
      <div key={s.id} className={cx("session-item", isActive && "active", renaming && "renaming")}>
        {renaming ? (
          <input
            ref={renameRef}
            className="session-rename"
            value={draftTitle}
            maxLength={80}
            autoFocus
            aria-label="Chat name"
            onChange={(e) => setDraftTitle(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                commitRename(s.id);
              } else if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                setRenamingId(null);
              }
            }}
            onBlur={() => commitRename(s.id)}
          />
        ) : (
          <>
            <button
              className="session-open"
              onClick={() => selectSession(s.id)}
              onDoubleClick={() => beginRename(s)}
              title={`${s.title} · double-click to rename`}
            >
              <span className="session-ico">
                {isStreaming ? <span className="spin"><Icon name="refresh" size={13} /></span> : <Icon name="chat" size={14} />}
              </span>
              <span className="title">{s.title}</span>
              {isStreaming ? <span className="session-live" aria-hidden="true" /> : null}
            </button>
            <span className="session-actions">
              <button
                className="icon-btn"
                title="Duplicate chat"
                aria-label={`Duplicate ${s.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  duplicateSession(s);
                }}
              >
                <Icon name="copy" size={13} />
              </button>
              <button
                className="icon-btn"
                title="Rename chat"
                aria-label={`Rename ${s.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  beginRename(s);
                }}
              >
                <Icon name="edit" size={13} />
              </button>
              <button
                className="icon-btn danger"
                title={isStreaming ? "Stop the reply before deleting" : "Delete chat"}
                aria-label={`Delete ${s.title}`}
                disabled={isStreaming}
                onClick={(e) => {
                  e.stopPropagation();
                  removeSession(s);
                }}
              >
                <Icon name="trash" size={13} />
              </button>
            </span>
          </>
        )}
      </div>
    );
  };

  const renderAssistantStatus = (m: ChatMessage): ReactNode => {
    if (!m.pending) return null;
    const tokens = estTokens(live.textLen || (m.content.length + (m.reasoning?.length ?? 0)));
    const phase = live.phase || (m.reasoning && !m.content ? "Thinking…" : m.content ? "Writing reply…" : "Working…");
    const secs = live.pending && live.startedAt ? liveElapsed / 1000 : 0;
    const budget = Math.max(1, settings.maxTokens);
    const budgetPct = Math.min(100, (tokens / budget) * 100);
    return (
      <div className="working-wrap">
        <div className="working" role="status" aria-live="polite">
          <span className="spin working-spin">
            <Icon name="refresh" size={14} />
          </span>
          <span className="working-phase">{phase}</span>
          <span className="typing" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span className="working-stats mono">
            {secs > 0 ? `${secs.toFixed(1)}s` : ""}
            {tokens > 0 ? ` · ~${tokens} tok` : ""}
          </span>
        </div>
        <div className="working-budget">
          <ProgressBar value={budgetPct} label="Reply token budget used" size="sm" showPct={false} />
          <span className="tiny muted mono">
            ~{tokens} / {budget} tok
          </span>
        </div>
      </div>
    );
  };

  const renderMessage = (m: ChatMessage, index: number, list: ChatMessage[]) => {
    const isLast = index === list.length - 1;
    if (m.role === "user") {
      const editing = editingMsg?.id === m.id;
      return (
        <div className="msg user" key={m.id}>
          {editing ? (
            <div className="edit-box">
              <textarea
                className="textarea"
                rows={3}
                autoFocus
                aria-label="Edit message"
                value={editingMsg.text}
                onChange={(e) => setEditingMsg({ id: m.id, text: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    resendEdited(m);
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    setEditingMsg(null);
                  }
                }}
              />
              <div className="row" style={{ gap: 6, justifyContent: "flex-end", marginTop: 6 }}>
                <button className="btn ghost sm" onClick={() => setEditingMsg(null)}>
                  Cancel
                </button>
                <button
                  className="btn primary sm"
                  disabled={busy || !editingMsg.text.trim()}
                  onClick={() => resendEdited(m)}
                  title="Replace this message and regenerate from here (everything after it is removed)"
                >
                  <Icon name="send" size={13} /> Save &amp; resend
                </button>
              </div>
              <div className="tiny muted" style={{ marginTop: 4, textAlign: "right" }}>
                Replies after this message will be replaced.
              </div>
            </div>
          ) : (
            <div className="user-col">
              <div className="bubble">
                {m.content}
                {m.files?.length ? (
                  <div className="attach-list">
                    {m.files.map((f, i) => (
                      <span className="attach-chip static" key={i} title={`${f.name} · ${formatBytes(f.size)}${f.truncated ? " · trimmed" : ""}`}>
                        <Icon name="file" size={11} /> <span className="ellipsis">{f.name}</span> <em>{formatBytes(f.size)}</em>
                      </span>
                    ))}
                  </div>
                ) : null}
                {m.attachments?.length || m.videos?.length ? (
                  <div className="attach-media">
                    {(m.attachments ?? []).map((a, i) => (
                      <a
                        className="media-thumb"
                        key={`img-${i}`}
                        href={a.dataUrl}
                        target="_blank"
                        rel="noreferrer"
                        title={`${a.name}${a.note ? ` · ${a.note}` : ""}`}
                      >
                        <img src={a.dataUrl} alt={a.name} loading="lazy" />
                      </a>
                    ))}
                    {(m.videos ?? []).map((v, i) => (
                      <span
                        className="media-thumb media-video"
                        key={`vid-${i}`}
                        title={`${v.name} · ${v.frames} frame${v.frames === 1 ? "" : "s"}${v.durationSec ? ` · ${v.durationSec.toFixed(1)}s` : ""}`}
                      >
                        {v.poster ? <img src={v.poster} alt={v.name} loading="lazy" /> : <span className="tiny">{v.name}</span>}
                        <span className="media-badge">
                          <Icon name="play" size={10} /> Video
                        </span>
                      </span>
                    ))}
                  </div>
                ) : null}
              </div>
              {!busy && !editingMsg ? (
                <div className="msg-actions user-actions">
                  <button
                    className="btn ghost sm"
                    onClick={() => setEditingMsg({ id: m.id, text: m.content })}
                    title="Edit this message and ask again"
                  >
                    <Icon name="edit" size={12} /> Edit
                  </button>
                </div>
              ) : null}
            </div>
          )}
        </div>
      );
    }
    const hasReasoning = !!m.reasoning && m.reasoning.length > 0;
    const pendingHere = !!m.pending;
    const phaseTokens = pendingHere ? estTokens(m.reasoning?.length ?? 0) : 0;
    const st = m.stats;
    const metaBits: string[] = [];
    if (m.model) metaBits.push(m.model);
    if (st?.promptTokens) metaBits.push(`${st.promptTokens} in`);
    if (st?.completionTokens) metaBits.push(`${st.completionTokens} out`);
    if (st?.tokPerSec) metaBits.push(`${st.tokPerSec.toFixed(1)} tok/s`);
    if (st?.durationMs) metaBits.push(formatDuration(st.durationMs / 1000));
    if (st?.firstTokenMs !== undefined) metaBits.push(`first token ${(st.firstTokenMs / 1000).toFixed(1)}s`);
    if (m.pager && (m.pager.pagedMessages > 0 || m.pager.limited)) {
      const graphBit = m.pager.retrieval === "graph" && m.pager.graphEntities
        ? ` · graph ${m.pager.graphEntities.toLocaleString()} ent${m.pager.graphHops ? " · 2-hop" : ""}${m.pager.recallMs !== undefined ? ` · ${m.pager.recallMs} ms` : ""}`
        : "";
      metaBits.push(`ctx ${m.pager.activeTokens.toLocaleString()} tok · ${m.pager.pagedMessages.toLocaleString()} paged · ${m.pager.retrievedMessages} recalled${graphBit}`);
    }

    return (
      <div className={cx("msg assistant", pendingHere && "is-pending")} key={m.id}>
        <span className="avatar">
          <CatLogo size={24} />
        </span>
        <div className="bubble">
          {hasReasoning ? (
            <details className={cx("reasoning", pendingHere && !m.content && "live")} open={pendingHere && !m.content}>
              <summary>
                {pendingHere && !m.content ? (
                  <span className="spin"><Icon name="refresh" size={12} /></span>
                ) : (
                  <Icon name="brain" size={13} />
                )}
                {pendingHere && !m.content ? "Thinking" : "Thought process"}
                <span className="reasoning-meta mono">~{phaseTokens || estTokens((m.reasoning ?? "").length)} tok</span>
              </summary>
              <div className="reason-body">{m.reasoning}</div>
            </details>
          ) : null}

          {m.pending && !m.content ? renderAssistantStatus(m) : null}

          {m.content ? (
            <div className="md-wrap">
              <Markdown text={m.content} />
              {pendingHere ? <span className="cursor-blink" aria-hidden="true" /> : null}
            </div>
          ) : null}

          {!m.pending && !m.content && !m.error ? (
            <div className="small muted">
              {m.stopped
                ? "Stopped before any output."
                : m.toolCalls?.length
                  ? "The model used its tools but never wrote a final answer. Try a more specific request, or turn Agent tools off."
                  : m.reasoning
                    ? "The model spent its reply thinking and never wrote an answer. Turn Thinking off, raise output tokens, or try a stronger quant."
                    : "The model returned an empty reply. Try Regenerate or raising the output token limit."}
            </div>
          ) : null}

          {m.toolCalls?.length ? (
            <div className="tool-calls">
              {m.toolCalls.map((tc, i) => {
                const out = prettyToolOutput(tc.output, tc.error);
                return (
                  <details className={cx("tool-call", tc.pending && "running", tc.error && "failed")} key={tc.id ?? i}>
                    <summary>
                      <span className="pill outline">
                        <Icon name="wrench" size={11} /> {tc.name}
                      </span>
                      <code className="tool-call-args" title={tc.arguments}>{tc.arguments}</code>
                      {tc.pending ? (
                        <span className="tool-call-state"><span className="spin" aria-hidden="true" /> running…</span>
                      ) : tc.error ? (
                        <span className="tool-call-state bad"><Icon name="alert" size={12} /> failed</span>
                      ) : (
                        <span className="tool-call-state">
                          <Icon name="check" size={12} /> {tc.durationMs ? `${(tc.durationMs / 1000).toFixed(1)}s` : "done"}
                        </span>
                      )}
                    </summary>
                    {out ? <pre className="tool-call-out">{out}</pre> : null}
                  </details>
                );
              })}
            </div>
          ) : null}

          {m.error ? (
            <div className="msg-error" role="alert">
              <Icon name="alert" size={14} />
              <div>
                <b>Couldn't get a reply.</b> {m.error}
              </div>
            </div>
          ) : null}

          {m.stopped ? <span className="pill warn">Stopped</span> : null}

          {!pendingHere && (m.content || m.error) ? (
            <div className="msg-foot">
              {metaBits.length ? <span className="msg-meta">{metaBits.join(" · ")}</span> : <span />}
              <div className="msg-actions">
                {m.content ? (
                  <button
                    className="btn ghost sm"
                    onClick={() => void speakNow(m.content!, m.id)}
                    title={speakingId === m.id ? "Stop reading aloud" : "Read this reply aloud"}
                  >
                    <Icon name={speakingId === m.id ? "stop" : "volume"} size={13} /> {speakingId === m.id ? "Stop" : "Read aloud"}
                  </button>
                ) : null}
                {m.content ? (
                  <button className="btn ghost sm" onClick={() => void copyMsg(m)} title="Copy reply">
                    <Icon name="copy" size={13} /> Copy
                  </button>
                ) : null}
                {isLast && !busy && !m.error ? (
                  <button className="btn ghost sm" onClick={() => regenerate(m)} title="Generate this reply again">
                    <Icon name="refresh" size={13} /> Regenerate
                  </button>
                ) : null}
              </div>
            </div>
          ) : null}
        </div>
      </div>
    );
  };

  return (
    <div className="chat-layout">
      <aside className="session-rail" aria-label="Chats">
        <div className="rail-head">
          <button className="btn primary sm rail-new" onClick={startNewChat} title="Start a fresh conversation">
            <Icon name="plus" size={14} /> New chat
          </button>
        </div>
        {sessions.length >= 4 ? (
          <div className="rail-search">
            <Icon name="search" size={13} />
            <input
              className="input sm"
              placeholder="Search chats"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search chats"
            />
          </div>
        ) : null}
        <div className="session-list">
          {visibleSessions.length ? (
            visibleSessions.map(renderSession)
          ) : sessions.length ? (
            <div className="tiny muted rail-empty">No chats match “{query.trim()}”.</div>
          ) : (
            <div className="tiny muted rail-empty">No chats yet. Say hello below.</div>
          )}
        </div>
        <div className="rail-foot tiny muted">
          Chats are saved in this app profile. Double-click a chat name (or use the pencil) to rename it.
        </div>
      </aside>

      <div className="thread-wrap">
        <div className="messages" ref={scrollRef}>
          {showWelcome ? (
            <div className="welcome">
              <span className="welcome-logo">
                <CatLogo size={56} />
              </span>
              <span className="welcome-kicker">{greetingLine()}</span>
              <h2>What should we work on?</h2>
              <p>
                {selected && selected.ready ? (
                  <>
                    <b>{modelLabel(selected)}</b> is ready. Type below and MeowAI will load it on demand — switch models any time
                    from the <b>Model</b> selector in the composer.
                  </>
                ) : readyModels.length ? (
                  <>Pick a model from the <b>Model</b> selector in the composer, or download one from the Model Hub.</>
                ) : (
                  <>No model is ready yet. Open the Model Hub to download a GGUF — MeowAI checks how each quant fits this machine first.</>
                )}
              </p>
              {!selected && !readyModels.length ? (
                <div className="row" style={{ justifyContent: "center", marginBottom: 14 }}>
                  <button className="btn primary" onClick={() => ctx.openModel()}>
                    <Icon name="models" size={15} /> Open Model Hub
                  </button>
                </div>
              ) : null}
              <div className="starters">
                {STARTERS.map((s) => (
                  <button
                    key={s.label}
                    className="starter"
                    onClick={() => send(s.prompt)}
                    disabled={busy}
                    title={s.prompt}
                  >
                    <span className="starter-ico">
                      <Icon name={s.icon} size={15} />
                    </span>
                    <span>
                      <b>{s.label}</b>
                      <span className="starter-sub">{s.prompt}</span>
                    </span>
                  </button>
                ))}
              </div>
              <p className="tiny muted welcome-foot">
                Your chats stay in this app profile. Models, downloads and logs live inside one MeowAI home folder.
              </p>
            </div>
          ) : (
            <div className="messages-inner">
              {active!.messages.map((m, i, list) => renderMessage(m, i, list))}
            </div>
          )}
        </div>

        <div className="composer-wrap">
          {notice ? (
            <div className="composer-notice" role="status">
              <Icon name="alert" size={13} /> {notice}
              <button className="icon-btn" onClick={() => setNotice(null)} aria-label="Dismiss notice">
                <Icon name="x" size={12} />
              </button>
            </div>
          ) : null}
          <div className="composer">
            {pendingFiles.length || pendingImages.length || pendingVideos.length || readingFiles ? (
              <div className="attach-row" aria-label="Attached files and media">
                {pendingFiles.map((f, i) => (
                  <span className="attach-chip" key={`${f.name}-${i}`} title={`${f.name} · ${formatBytes(f.size)} · stays in this browser until sent to your local model`}>
                    <Icon name="file" size={11} /> <span className="ellipsis">{f.name}</span> <em>{formatBytes(f.size)}</em>
                    <button
                      className="attach-x"
                      aria-label={`Remove ${f.name}`}
                      onClick={() => setPendingFiles((xs) => xs.filter((_, j) => j !== i))}
                    >
                      <Icon name="x" size={10} />
                    </button>
                  </span>
                ))}
                {pendingImages.map((im, i) => (
                  <span
                    className="attach-chip media-chip"
                    key={`${im.name}-${i}`}
                    title={`${im.name} · ${im.note ?? "image"} · sent only to your local vision model`}
                  >
                    <img className="chip-thumb" src={im.dataUrl} alt="" />
                    <span className="ellipsis">{im.note ?? im.name}</span>
                    <button
                      className="attach-x"
                      aria-label={`Remove ${im.name}`}
                      onClick={() => setPendingImages((xs) => xs.filter((_, j) => j !== i))}
                    >
                      <Icon name="x" size={10} />
                    </button>
                  </span>
                ))}
                {pendingVideos.map((v, i) => (
                  <span
                    className="attach-chip media-chip"
                    key={`${v.name}-${i}`}
                    title={`${v.name} · ${v.frames} frames${v.durationSec ? ` · ${v.durationSec.toFixed(1)}s` : ""}`}
                  >
                    {v.poster ? <img className="chip-thumb" src={v.poster} alt="" /> : <Icon name="play" size={11} />}
                    <span className="ellipsis">{v.name}</span>
                    <em>{v.frames} frames</em>
                    <button
                      className="attach-x"
                      aria-label={`Remove ${v.name}`}
                      onClick={() => setPendingVideos((xs) => xs.filter((_, j) => j !== i))}
                    >
                      <Icon name="x" size={10} />
                    </button>
                  </span>
                ))}
                {readingFiles ? (
                  <span className="attach-chip">
                    <span className="spin"><Icon name="refresh" size={11} /></span> Reading…
                  </span>
                ) : null}
              </div>
            ) : null}
            <textarea
              ref={taRef}
              value={input}
              rows={1}
              placeholder={selected?.ready ? `Message ${modelLabel(selected)}…` : "Pick or download a model, then say hello…"}
              aria-label="Message"
              onChange={(e) => {
                setInput(e.target.value);
                autoGrow(e.target);
                if (notice) setNotice(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  if (!busy) send();
                }
              }}
            />
            <div className="composer-foot">
              <div className="composer-tools">
        <div className="chat-modelbar composer-modelbar">
          <div className="model-select-wrap" ref={menuWrapRef}>
            <button
              className={cx("model-select-btn", modelMenu && "open")}
              onClick={() => {
                setModelMenu((v) => !v);
                setSettingsOpen(false);
                setModelQuery("");
              }}
              aria-haspopup="listbox"
              aria-expanded={modelMenu}
              title="Choose the model for this chat"
            >
              <span className="model-select-ico">
                <Icon name="models" size={17} />
              </span>
              <span className="model-select-text">
                <span className="model-select-cap">Model</span>
                <span className="model-select-name">
                  {selected ? modelLabel(selected) : readyModels.length ? "Choose a model" : "No model ready"}
                </span>
                <span className="model-select-desc">
                  {selected
                    ? [
                        liveModeDescription(liveLoaded, selected.groupId),
                        modelDescription(selected),
                        liveLoaded?.groupId === selected.groupId ? `${liveLoaded.contextSize.toLocaleString()} ctx` : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")
                    : "Pick a downloaded model or open the Model Hub"}
                </span>
              </span>
              {selected ? (
                liveLoaded?.groupId === selected.groupId ? (
                  <span className="pill ok model-select-state" title={liveLoaded.modeLabel ?? "llama.cpp"}>
                    <span className="dot live" /> {liveLoaded.streaming ? "Stream live" : "Live"}
                  </span>
                ) : (
                  <span className="pill outline model-select-state">On demand</span>
                )
              ) : null}
              <Icon name="chevron" size={15} />
            </button>

            {modelMenu ? (
              <div className="model-menu" role="listbox" aria-label="Models">
                <div className="model-menu-search">
                  <Icon name="search" size={14} />
                  <input
                    className="input sm"
                    autoFocus
                    placeholder="Search models"
                    value={modelQuery}
                    onChange={(e) => setModelQuery(e.target.value)}
                    onKeyDown={(e) => e.stopPropagation()}
                  />
                </div>
                {liveLoaded ? (
                  <div className="model-menu-loaded">
                    <span className="row" style={{ gap: 6 }}>
                      <span className="dot live" />
                      <b className="small ellipsis">{(() => { const lv = models.find((x) => x.groupId === liveLoaded.groupId); return lv ? modelLabel(lv) : liveLoaded.displayName; })()}</b>
                      {liveLoaded.streaming ? (
                        <span className="pill accent tiny-pill" title={liveLoaded.modeLabel ?? "MeowAI Stream"}>
                          {liveLoaded.modeLabel ?? "MeowAI Stream"}
                        </span>
                      ) : null}
                    </span>
                    <button className="btn ghost sm" onClick={() => void eject()} disabled={ejecting || busy} title="Unload from memory">
                      <Icon name="eject" size={13} /> {ejecting ? "Ejecting…" : "Eject"}
                    </button>
                  </div>
                ) : null}
                <div className="model-menu-list">
                  {menuModels.length ? (
                    menuModels.map((m) => {
                      const isSel = m.groupId === modelId;
                      return (
                        <button
                          key={m.groupId}
                          role="option"
                          aria-selected={isSel}
                          className={cx("model-option", isSel && "selected")}
                          onClick={() => (m.ready ? pickModel(m.groupId) : (setModelMenu(false), ctx.openModel()))}
                        >
                          <span className="model-option-main">
                            <span className="model-option-name ellipsis">
                              {modelLabel(m)}
                              {liveLoaded?.groupId === m.groupId ? (
                                <span className="pill ok tiny-pill">{liveLoaded.streaming ? "Stream" : "Live"}</span>
                              ) : null}
                            </span>
                            <span className="model-option-sub ellipsis">
                              {[m.repoId, m.quant, m.totalBytes ? formatBytes(m.totalBytes) : null].filter(Boolean).join(" · ")}
                            </span>
                          </span>
                          <span className="model-option-side">
                            {m.ready ? <FitPill fit={m.fit} short /> : <span className="pill outline">{m.status}</span>}
                            {isSel ? <Icon name="check" size={15} /> : null}
                          </span>
                        </button>
                      );
                    })
                  ) : models.length ? (
                    <div className="empty tiny">No models match “{modelQuery.trim()}”.</div>
                  ) : (
                    <div className="empty tiny">No models downloaded yet. Open the Model Hub to add one.</div>
                  )}
                </div>
                <div className="model-menu-foot">
                  <button
                    className="btn ghost sm"
                    onClick={() => {
                      setModelMenu(false);
                      ctx.openModel();
                    }}
                  >
                    <Icon name="globe" size={13} /> Search Hugging Face…
                  </button>
                  <button className="btn ghost sm" onClick={() => void loadModels()} title="Rescan models">
                    <Icon name="refresh" size={13} /> Rescan
                  </button>
                </div>
              </div>
            ) : null}
          </div>

          <div className="chat-modelbar-right">
            {selected?.quant ? <span className="pill hide-sm">{selected.quant}</span> : null}
            {selected && selected.fit ? <span className="hide-sm"><FitPill fit={selected.fit} short /></span> : null}
            <button
              className="btn ghost sm"
              disabled={!active || active.messages.length === 0 || busy}
              onClick={() => active && exportChat(active)}
              title="Export this chat as a Markdown file"
            >
              <Icon name="download" size={14} /> <span className="hide-sm">Export</span>
            </button>
            <button className="btn ghost sm" onClick={() => ctx.openModel()} title="Open Model Hub">
              <Icon name="download" size={14} /> Get models
            </button>
          </div>
        </div>
                <input
                  ref={fileRef}
                  type="file"
                  multiple
                  style={{ display: "none" }}
                  accept=".txt,.md,.markdown,.csv,.tsv,.json,.jsonl,.yaml,.yml,.toml,.log,.xml,.html,.htm,.css,.js,.jsx,.ts,.tsx,.py,.rs,.go,.java,.c,.h,.cpp,.hpp,.cs,.rb,.php,.sh,.bash,.zsh,.sql,.ini,.cfg,.conf,.tex,.srt,.vtt,.env,.pdf,.docx,image/png,image/jpeg,image/webp,image/gif,image/bmp,video/mp4,video/webm,video/quicktime,video/x-m4v,video/*,text/*"
                  onChange={(e) => {
                    if (e.target.files?.length) void addFiles(e.target.files);
                  }}
                  tabIndex={-1}
                  aria-hidden="true"
                />
                <button
                  className="tool-pill"
                  onClick={() => fileRef.current?.click()}
                  title={`Attach documents (txt, md, pdf, docx, code, CSV, JSON), images or a short video — stays local and goes only to your local model (up to ${MAX_ATTACH_FILES} docs, ${MAX_IMAGES} images, ${MAX_VIDEOS} video)`}
                >
                  <Icon name="paperclip" size={14} />
                  Attach
                  {pendingFiles.length + pendingImages.length + pendingVideos.length ? (
                    <span className="tool-pill-state">{pendingFiles.length + pendingImages.length + pendingVideos.length}</span>
                  ) : null}
                </button>
                <div className="composer-pop-wrap" ref={settingsWrapRef}>
                  <button
                    className={cx("tool-pill", settings.thinking && "on")}
                    onClick={() => {
                      setSettingsOpen(false);
                      setSettings((s) => ({ ...s, thinking: !s.thinking }));
                    }}
                    aria-pressed={settings.thinking}
                    title={
                      settings.thinking
                        ? "Thinking is on: the model reasons before answering (slower, deeper)"
                        : "Thinking is off: faster direct answers. Turn on for reasoning models."
                    }
                  >
                    <Icon name="brain" size={14} />
                    Thinking
                    <span className="tool-pill-state">{settings.thinking ? "On" : "Off"}</span>
                  </button>
                </div>
                <button
                  className={cx("tool-pill", settings.agent && tools.length > 0 && "on")}
                  onClick={() => {
                    setSettingsOpen(false);
                    setModelMenu(false);
                    setSettings((s) => ({ ...s, agent: !s.agent }));
                  }}
                  aria-pressed={settings.agent}
                  title={
                    tools.length === 0
                      ? "No agent tools are enabled. Enable them in Extensions."
                      : settings.agent
                        ? "Agent tools are on: the model can search the web, browse, read files and call MCP tools when it needs to."
                        : "Agent tools are off: the model answers from its own knowledge only."
                  }
                >
                  <Icon name="wrench" size={14} />
                  Agent tools
                  <span className="tool-pill-state">
                    {tools.length === 0 ? "None" : settings.agent ? `On · ${tools.length}` : "Off"}
                  </span>
                </button>
                <button
                  className={cx("tool-pill", listening && "on rec")}
                  onClick={() => void toggleDictation()}
                  aria-pressed={listening}
                  title={
                    listening
                      ? "Stop dictation"
                      : "Dictate: speak and your words appear in the message (live speech recognition, or local whisper fallback)"
                  }
                >
                  <Icon name="mic" size={14} />
                  {listening ? "Listening…" : "Dictate"}
                </button>
                <button
                  className={cx("tool-pill", settingsOpen && "on")}
                  onClick={() => {
                    setSettingsOpen((v) => !v);
                    setModelMenu(false);
                  }}
                  aria-expanded={settingsOpen}
                  title="Chat settings: temperature, reply length, system prompt"
                >
                  <Icon name="sliders" size={14} />
                  Chat settings
                </button>
              </div>
              {busy ? (
                <button className="send-btn stop" onClick={stop} aria-label="Stop generating" title="Stop generating (keeps partial reply)">
                  <Icon name="stop" size={15} />
                </button>
              ) : (
                <button
                  className="send-btn"
                  onClick={() => send()}
                  disabled={!input.trim()}
                  aria-label="Send message"
                  title="Send (Enter)"
                >
                  <Icon name="send" size={16} />
                </button>
              )}
            </div>

            {settingsOpen ? (
              <div className="chat-settings-pop" role="dialog" aria-label="Chat settings">
                <div className="row between" style={{ marginBottom: 8 }}>
                  <b className="small">
                    <Icon name="sliders" size={14} /> Chat settings
                  </b>
                  <button
                    className="btn ghost sm"
                    onClick={() => setSettings(DEFAULT_SETTINGS)}
                    title="Reset to defaults"
                  >
                    Reset
                  </button>
                </div>
                <label className="field small">
                  <span className="row between">
                    <span>Temperature</span>
                    <span className="mono">{settings.temperature.toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={settings.temperature}
                    onChange={(e) => setSettings((s) => ({ ...s, temperature: Number(e.target.value) }))}
                    aria-label="Temperature"
                  />
                  <span className="tiny muted">Lower is focused and predictable; higher is more creative.</span>
                </label>
                <label className="field small">
                  Context window
                  <select
                    className="input sm"
                    value={settings.contextSize}
                    onChange={(e) => setSettings((s) => ({ ...s, contextSize: Number(e.target.value) }))}
                    aria-label="Context window"
                  >
                    <option value={0}>Auto — largest safe window for this machine</option>
                    <option value={8192}>8,192 tokens</option>
                    <option value={16384}>16,384 tokens</option>
                    <option value={32768}>32,768 tokens</option>
                    <option value={65536}>65,536 tokens</option>
                    <option value={131072}>131,072 tokens</option>
                    <option value={262144}>262,144 tokens (big RAM)</option>
                    <option value={524288}>524,288 tokens (big RAM)</option>
                    <option value={1048576}>1,048,576 tokens — 1M (big RAM; auto-clamped to KV budget)</option>
                  </select>
                  <span className="tiny muted">
                    Total prompt + reply room. Auto picks 32,768 on 16 GB, 65,536 on 24–48 GB and 131,072 on 48 GB+; the engine caps requests to what fits memory. Changing it reloads the model on your next message.
                  </span>
                </label>
                <label className="field small">
                  Max reply tokens
                  <select
                    className="input sm"
                    value={settings.maxTokens}
                    onChange={(e) => setSettings((s) => ({ ...s, maxTokens: Number(e.target.value) }))}
                  >
                    {[512, 1024, 2048, 4096, 8192, 16384].map((n) => (
                      <option key={n} value={n}>
                        {n.toLocaleString()} tokens
                      </option>
                    ))}
                  </select>
                  <span className="tiny muted">Caps each reply so a rambling model never hangs the chat (default 2,048).</span>
                </label>
                <label className="field small">
                  System prompt
                  <textarea
                    className="textarea"
                    rows={3}
                    value={settings.system}
                    maxLength={8000}
                    placeholder="Optional: e.g. You are a concise, friendly assistant."
                    onChange={(e) => setSettings((s) => ({ ...s, system: e.target.value }))}
                  />
                </label>
                <div className="field small">
                  <span>Prompt presets</span>
                  <div className="preset-chips" role="group" aria-label="Prompt presets">
                    {PROMPT_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        className={cx("preset-chip", settings.system === p.system && "active")}
                        aria-pressed={settings.system === p.system}
                        title={p.system || "No system prompt — the model's default behavior"}
                        onClick={() => setSettings((s) => ({ ...s, system: p.system }))}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="sampling-grid">
                  <label className="field small">
                    <span className="row between">
                      <span>Top P</span>
                      <span className="mono">{settings.topP.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0.05}
                      max={1}
                      step={0.05}
                      value={settings.topP}
                      onChange={(e) => setSettings((s) => ({ ...s, topP: Number(e.target.value) }))}
                      aria-label="Top P"
                    />
                  </label>
                  <label className="field small">
                    Top K
                    <select
                      className="input sm"
                      value={settings.topK}
                      onChange={(e) => setSettings((s) => ({ ...s, topK: Number(e.target.value) }))}
                      aria-label="Top K"
                    >
                      {[0, 10, 20, 40, 64, 100].map((n) => (
                        <option key={n} value={n}>
                          {n === 0 ? "Off" : n}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field small">
                    Repeat penalty
                    <input
                      className="input sm"
                      type="number"
                      min={0.5}
                      max={2}
                      step={0.05}
                      value={settings.repeatPenalty}
                      onChange={(e) => setSettings((s) => ({ ...s, repeatPenalty: Number(e.target.value) || 1 }))}
                      aria-label="Repeat penalty"
                    />
                  </label>
                  <label className="field small">
                    Seed
                    <input
                      className="input sm"
                      type="number"
                      min={-1}
                      max={2147483647}
                      step={1}
                      value={settings.seed}
                      onChange={(e) => setSettings((s) => ({ ...s, seed: Math.max(-1, Math.round(Number(e.target.value) || -1)) }))}
                      title="-1 = a new random seed for every reply; set a number for reproducible replies"
                      aria-label="Seed"
                    />
                  </label>
                </div>
                <label className="check-row small" style={{ cursor: "pointer", marginTop: 2 }}>
                  <input
                    type="checkbox"
                    checked={settings.vision}
                    onChange={(e) => setSettings((s) => ({ ...s, vision: e.target.checked }))}
                  />
                  <span>Vision — allow images &amp; video frames (needs a projector: Model Hub → Add vision)</span>
                </label>
                <div className="voice-box">
                  <div className="row between" style={{ gap: 8 }}>
                    <b className="small">
                      <Icon name="volume" size={13} /> Voice
                    </b>
                    <span className="tiny muted">
                      {ttsReady ? "System voices (say) + browser fallback" : "Browser speech synthesis"}
                      {whisperReady ? " · whisper ready" : ""}
                    </span>
                  </div>
                  <div className="sampling-grid">
                    <label className="field small">
                      Read-aloud voice
                      <select
                        className="input sm"
                        value={settings.voice}
                        onChange={(e) => setSettings((s) => ({ ...s, voice: e.target.value }))}
                        aria-label="Read-aloud voice"
                      >
                        <option value="">{ttsReady ? "Default (system)" : "Browser default"}</option>
                        {voices.map((v) => (
                          <option key={`${v.locale}-${v.name}`} value={v.name}>
                            {v.name} · {v.locale}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="field small">
                      <span className="row between">
                        <span>Speaking rate</span>
                        <span className="mono">{settings.voiceRate}</span>
                      </span>
                      <input
                        type="range"
                        min={110}
                        max={280}
                        step={5}
                        value={settings.voiceRate}
                        onChange={(e) => setSettings((s) => ({ ...s, voiceRate: Number(e.target.value) }))}
                        aria-label="Speaking rate"
                      />
                    </label>
                    <label className="field small">
                      Dictation language
                      <select
                        className="input sm"
                        value={settings.dictationLang}
                        onChange={(e) => setSettings((s) => ({ ...s, dictationLang: e.target.value }))}
                        aria-label="Dictation language"
                      >
                        {["en-US", "en-GB", "en-IN", "ur-PK", "hi-IN", "ar-SA", "es-ES", "fr-FR", "de-DE", "pt-BR", "zh-CN", "ja-JP"].map((l) => (
                          <option key={l} value={l}>
                            {l}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <label className="check-row small" style={{ cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={settings.autoRead}
                      onChange={(e) => setSettings((s) => ({ ...s, autoRead: e.target.checked }))}
                    />
                    <span>Auto-read finished replies aloud</span>
                  </label>
                  {!whisperReady ? (
                    <div className="tiny muted">
                      Live dictation uses your browser&apos;s speech recognition (Chrome / Edge, or macOS with microphone + speech
                      permission). Offline fallback needs <code>whisper-cli</code> in <code>~/.meowai/bin/whisper/</code>.
                    </div>
                  ) : null}
                </div>
                <div className="ctx-stream-box">
                  <div className="row between">
                    <b className="small">
                      <Icon name="disk" size={14} /> Context streaming (Graph Memory + disk paging)
                    </b>
                    <span className={cx("pill", settings.contextStreaming ? "ok" : "outline")}>
                      {settings.contextStreaming ? "On" : "Off"}
                    </span>
                  </div>
                  <label className="check-row small" style={{ cursor: "pointer", marginTop: 6 }}>
                    <input
                      type="checkbox"
                      checked={settings.contextStreaming}
                      onChange={(e) => setSettings((s) => ({ ...s, contextStreaming: e.target.checked }))}
                    />
                    Page long conversations through disk automatically
                  </label>
                  <label className="field small" style={{ marginTop: 6 }}>
                    Conversation memory limit (on disk)
                    <select
                      className="input sm"
                      value={settings.memoryTokens}
                      onChange={(e) => setSettings((s) => ({ ...s, memoryTokens: Number(e.target.value) }))}
                      aria-label="Conversation memory limit"
                    >
                      <option value={128000}>128,000 tokens</option>
                      <option value={256000}>256,000 tokens</option>
                      <option value={512000}>512,000 tokens</option>
                      <option value={1048576}>1,000,000 tokens (1M)</option>
                    </select>
                  </label>
                  <span className="tiny muted">
                    When a chat outgrows the active model window, older turns stay on disk in <code>~/.meowai/context</code> and
                    each request gets the recent turns plus passages recalled through the <b>Graph Memory Engine</b> (turns ↔ entities ↔
                    co-occurrence, two-hop lookup). Chats up to 1M tokens keep working without an oversized context in RAM, and a fact
                    stored in one message can be pulled in when another message only mentions the related entity. Bigger RAM/GPU raises the
                    active window and speed; smaller machines simply stream from disk.
                  </span>
                </div>
                <div className="tiny muted">
                  Tip: <b>Thinking</b> only affects reasoning models (Qwen3 / Qwen3.5 style). Other models ignore it. Top P / Top K /
                  Repeat penalty / Seed are sent straight to llama.cpp.
                </div>
              </div>
            ) : null}
          </div>
          <div className="composer-foot-note tiny muted">
            Runs locally with llama.cpp · prompts never leave this machine.
            {listening ? (
              <span className="live-note">
                {" "}
                · <span className="rec-dot" /> {interim ? `“${interim}”` : notice || "Listening…"}
              </span>
            ) : null}
            {live.pending ? (
              <span className="live-note">
                {" "}
                · <span className="spin"><Icon name="refresh" size={11} /></span> {live.phase || "Working…"} {liveElapsed > 0 ? `${(liveElapsed / 1000).toFixed(1)}s` : ""}
              </span>
            ) : null}
            {(() => {
              const p = [...(active?.messages ?? [])].reverse().find((m) => m.pager)?.pager;
              if (!p || (p.pagedMessages === 0 && !p.limited)) return null;
              return (
                <span className="live-note">
                  {" "}
                  · Context stream: {p.keptMessages.toLocaleString()} msgs ({p.activeTokens.toLocaleString()} tok active) · {p.pagedMessages.toLocaleString()} paged to disk · {p.retrievedMessages} recalled{p.retrieval === "graph" && p.graphEntities ? ` via graph (${p.graphEntities.toLocaleString()} ent · ${(p.graphEdges ?? 0).toLocaleString()} links${p.graphHops ? " · 2-hop" : ""}${p.recallMs !== undefined ? ` · ${p.recallMs} ms${p.graphMode === "incremental" ? " · incremental" : p.graphMode === "full" ? " · indexed" : ""}` : ""})` : ""} · memory {p.logicalTokens.toLocaleString()}/{p.limit.toLocaleString()} tok{p.limited ? " · limit reached" : ""}
                </span>
              );
            })()}
          </div>
        </div>
      </div>
      {confirmRemove ? (
        <ConfirmDialog
          title={`Delete chat “${confirmRemove.title}”?`}
          body={`This removes ${confirmRemove.messages.length} message${confirmRemove.messages.length === 1 ? "" : "s"} from this browser. It cannot be undone.`}
          confirmLabel="Delete chat"
          danger
          onCancel={() => setConfirmRemove(null)}
          onConfirm={confirmRemoveSession}
        />
      ) : null}
    </div>
  );
}
