// Shapes mirror meow-core's serde camelCase payloads. Optional where the API
// legitimately omits data (e.g. missing file sizes on the Hub).

export type FitTier = 'great' | 'good' | 'offload' | 'too_big';

export interface FitEstimate {
  tier: FitTier;
  label: string;
  headline: string;
  detail: string;
  basis: string;
  estimated: boolean;
  isMoe: boolean;
  diskStreaming: boolean;
  fullyOnGpu: boolean;
  weightsBytes: number;
  kvBytes: number;
  overheadBytes: number;
  memoryBudgetBytes: number;
  gpuBudgetBytes: number;
  recommendedContext: number;
  recommendedGpuLayers: number;
  diskSpaceNeededBytes: number;
  availableDiskBytes: number;
  availableRamBytes: number;
}

export interface GpuInfo {
  name: string;
  backend: string;
  unifiedMemory: boolean;
  vramTotalBytes: number | null;
  vramFreeBytes: number | null;
}

export interface Hardware {
  os: string;
  arch: string;
  cpuName: string;
  physicalCores: number;
  logicalCores: number;
  totalRamBytes: number;
  availableRamBytes: number;
  unifiedMemory: boolean;
  gpus: GpuInfo[];
  diskTotalBytes: number;
  diskFreeBytes: number;
  /** macOS memory-pressure level: 1 normal, 2 warning, 4 critical. */
  memoryPressureLevel?: number | null;
  swapUsedBytes?: number;
  swapTotalBytes?: number;
}

export interface InventoryStats {
  totalArtifacts: number;
  ready: number;
  downloading: number;
  interrupted: number;
  failed: number;
  missing: number;
  pending: number;
  modelCount: number;
  modelBytes: number;
  partialBytes: number;
  runtimeBytes: number;
}

export interface ModelFileView {
  id: string;
  filename: string;
  size: number | null;
  downloadedBytes: number;
  status: string;
  error: string | null;
  sha256: string | null;
  shardIndex: number | null;
  shardTotal: number | null;
  relPath: string;
}

export interface DraftView {
  id: string;
  filename: string;
  label: string;
  kind: string;
  size: number | null;
  downloadedBytes: number;
  status: string;
  error: string | null;
  progress: number;
}

export interface DraftHead {
  filename: string;
  size: number | null;
  sha256: string | null;
  kind: string;
  label: string;
  quant: string | null;
}

export interface Projector {
  filename: string;
  size: number | null;
  sha256: string | null;
  label: string;
  quant: string | null;
}

export interface ChatImage {
  name: string;
  mime: string;
  /** Small data URL kept in this browser and sent only to your local model. */
  dataUrl: string;
  /** e.g. "frame @ 2.4s" for video frames */
  note?: string;
}

export interface ChatVideo {
  name: string;
  size: number;
  /** Number of sampled frames (first + middle + last) sent with the request. */
  frames: number;
  durationSec?: number;
  /** Poster frame shown in the chat bubble. */
  poster?: string;
  /** Sampled frames as JPEG data URLs, sent to a vision-capable model. */
  frameData?: { dataUrl: string; t: number }[];
}

export interface VoiceInfo {
  name: string;
  locale: string;
  sample?: string | null;
}

export interface WhisperStatus {
  installed: boolean;
  cli?: string | null;
  model?: string | null;
}

export interface VoiceList {
  voices: VoiceInfo[];
  tts: boolean;
  whisper: WhisperStatus;
}

export interface ModelGroupView {
  groupId: string;
  name: string;
  repoId: string | null;
  variant: string | null;
  quant: string | null;
  status: string;
  active: boolean;
  ready: boolean;
  loaded: boolean;
  loadedContext: number | null;
  totalBytes: number;
  downloadedBytes: number;
  progress: number;
  fit: FitEstimate;
  primaryFile: string | null;
  files: ModelFileView[];
  draft?: DraftView | null;
  /** Multimodal projector (`mmproj`) for image / video-frame input. */
  projector?: DraftView | null;
  createdAt: number;
  updatedAt: number;
}

export interface LoadedInfo {
  groupId: string;
  displayName: string;
  port: number;
  pid: number | null;
  contextSize: number;
  fitTier: FitTier;
  fitLabel: string;
  primaryFile: string;
  modelPath: string;
  startedAt: number;
  /** "standard" (llama.cpp profile) or "stream" (MeowAI Stream MoE streaming engine). */
  mode?: string;
  modeLabel?: string;
  /** True when the model is running through the disk-streaming MoE profile. */
  streaming?: boolean;
  /** Hot-expert MoE cache size in MiB when streaming. */
  cacheMib?: number | null;
  /** Active speculative decoding mode, e.g. "mtp n=4", "dflash n=2" or "ngram". */
  spec?: string | null;
  /** Multimodal projector loaded (`--mmproj`), e.g. "vision (mmproj-F16.gguf)". */
  vision?: string | null;
}

export interface DownloadProgress {
  groupId: string;
  name: string;
  repoId: string | null;
  variant: string | null;
  quant: string | null;
  kind: string;
  status: "downloading" | "verifying";
  progress: number;
  downloadedBytes: number;
  totalBytes: number;
}

export interface Overview {
  name: string;
  version: string;
  home: string;
  startedAt: number;
  uptimeSeconds: number;
  hardware: Hardware;
  stats: InventoryStats;
  loaded: LoadedInfo | null;
  activeDownloads: string[];
  /** Present on newer daemons; defaults to [] on older ones. */
  downloads?: DownloadProgress[];
  openaiBaseUrl: string;
  license: string;
  llamaServer: string | null;
}

export interface HubPreset {
  id: string;
  title: string;
  repoId: string;
  blurb: string;
  tags: string[];
  featured: boolean;
}

export interface HubSearchItem {
  id: string;
  author: string | null;
  downloads: number;
  likes: number;
  pipelineTag: string | null;
  lastModified: string | null;
  gated: unknown;
  tags: string[];
  uncensored: boolean;
  approxRepoBytes: number;
  /** Machine-aware fit of the best variant on the machine running the daemon. */
  fit?: FitEstimate | null;
  bestVariantKey?: string | null;
  bestVariantLabel?: string | null;
  bestVariantBytes?: number | null;
  variantCount?: number;
  paramsB?: number | null;
  isMoe?: boolean;
  recommended?: boolean;
  suitability?: number;
  recommendation?: string | null;
}

export interface HubSearchMachine {
  cpu: string;
  totalRamBytes: number;
  availableRamBytes: number;
  unifiedMemory: boolean;
  gpu: string | null;
}

export interface HubSearchResponse {
  items: HubSearchItem[];
  query: string;
  recommendedCount: number;
  machine: HubSearchMachine;
}

export interface HubFile {
  filename: string;
  size: number | null;
  sha256: string | null;
  shardIndex: number | null;
  shardTotal: number | null;
}

export interface HubVariant {
  key: string;
  label: string;
  quant: string | null;
  files: HubFile[];
  totalBytes: number;
  groupId: string;
  fit: FitEstimate;
}

export interface HubModelDetail {
  repoId: string;
  author: string | null;
  downloads: number;
  likes: number;
  pipelineTag: string | null;
  lastModified: string | null;
  gated: unknown;
  tags: string[];
  uncensored: boolean;
  license: string | null;
  totalRepoBytes: number;
  variants: HubVariant[];
  recommendedVariantKey?: string | null;
  draftHeads?: DraftHead[];
  /** Multimodal projectors (`mmproj`) published in this repo. */
  projectors?: Projector[];
}

export interface PublicKey {
  id: string;
  name: string;
  prefix: string;
  scopes: string[];
  createdAt: number;
  lastUsedAt: number | null;
  revoked: boolean;
}

export interface Extension {
  id: string;
  kind: 'feature' | 'mcp' | 'skill' | 'tool';
  name: string;
  description: string;
  config: unknown;
  enabled: boolean;
  source: string;
  version: string | null;
  installedAt: number;
  updatedAt: number;
}

export interface Check {
  status: 'pass' | 'warn' | 'fail';
  name: string;
  detail: string;
}

export interface ReconcileSummary {
  ready: number;
  interrupted: number;
  missing: number;
  registeredLocal: number;
  incompleteGroups: number;
  orphanPartials: number;
}

export interface OrphanFile {
  relPath: string;
  bytes: number;
}

export interface IncompleteGroup {
  groupId: string;
  name: string;
  presentShards: number;
  expectedShards: number;
}

export interface DoctorReport {
  ok: boolean;
  generatedAt: number;
  home: string;
  checks: Check[];
  stats: InventoryStats;
  reconcile: ReconcileSummary;
  orphanPartials: OrphanFile[];
  incompleteGroups: IncompleteGroup[];
  llamaServer: string | null;
  llamaVersion: string | null;
  diskFreeBytes: number;
}

export interface Artifact {
  id: string;
  kind: string;
  source: string;
  repoId: string | null;
  filename: string;
  name: string;
  relPath: string;
  url: string | null;
  expectedBytes: number | null;
  downloadedBytes: number;
  sha256: string | null;
  status: string;
  error: string | null;
  groupId: string | null;
  groupOrder: number;
  shardIndex: number | null;
  shardTotal: number | null;
  variant: string | null;
  createdAt: number;
  updatedAt: number;
  completedAt: number | null;
}

export interface Inventory {
  home: string;
  artifacts: Artifact[];
  stats: InventoryStats;
  orphanPartials: OrphanFile[];
  incompleteGroups: IncompleteGroup[];
  incompleteFiles: unknown[];
  generatedAt: number;
}

export interface Settings {
  home: string;
  bind: string;
  idleUnloadSecs: number;
  reserveRamMib: number;
  startupTimeoutSecs: number;
  hfEndpoint: string;
  hfTokenConfigured: boolean;
  localBootstrapEnabled: boolean;
  license: string;
  version: string;
}

export interface Bootstrap {
  apiKey: string;
  baseUrl: string;
  openaiBaseUrl: string;
  home: string;
  version: string;
}

// ---- chat (local to the UI) ------------------------------------------------

export interface ChatToolCall {
  id?: string;
  name: string;
  arguments: string;
  /** Text returned by the tool, shown under the step while the agent works. */
  output?: string;
  error?: string;
  pending?: boolean;
  durationMs?: number;
}

/** A tool the model may call (built-in or discovered from an MCP server). */
export interface ToolInfo {
  name: string;
  title?: string;
  description: string;
  parameters: Record<string, unknown>;
  kind: 'builtin' | 'mcp';
  server?: string | null;
  extensionId?: string;
  group?: string;
}

export interface ToolCallResponse {
  ok: boolean;
  name: string;
  result?: unknown;
  error?: string;
}

export interface ChatFile {
  name: string;
  /** Original size in bytes (may exceed the stored text when truncated). */
  size: number;
  /** UTF-8 text kept in this browser and sent only to your local model. */
  text: string;
  truncated?: boolean;
}

export interface PagerStats {
  enabled: boolean;
  totalMessages: number;
  keptMessages: number;
  pagedMessages: number;
  retrievedMessages: number;
  retrievedTokens: number;
  logicalTokens: number;
  activeTokens: number;
  budget: number;
  limit: number;
  limited: boolean;
  /** Which retriever produced the recalled passages. */
  retrieval?: 'graph' | 'lexical' | 'none';
  graphEntities?: number;
  graphEdges?: number;
  graphHops?: number;
  matchedEntities?: string[];
  /** Wall-clock milliseconds spent building/querying the memory graph for this reply. */
  recallMs?: number;
  /** Graph cache status for this reply. */
  graphMode?: 'full' | 'incremental' | 'cached';
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  reasoning?: string;
  toolCalls?: ChatToolCall[];
  assistantToolCalls?: unknown[];
  pending?: boolean;
  stopped?: boolean;
  error?: string;
  model?: string;
  createdAt: number;
  /** Local documents attached to a user message (text/PDF/DOCX/XLSX/CSV/code). */
  files?: ChatFile[];
  /** Images (and video frames) attached to a user message. */
  attachments?: ChatImage[];
  /** Source video summaries for attached frame grids. */
  videos?: ChatVideo[];
  stats?: {
    promptTokens?: number;
    completionTokens?: number;
    durationMs?: number;
    tokPerSec?: number;
    firstTokenMs?: number;
  };
  /** Context Streaming Engine stats for the turn that produced this reply. */
  pager?: PagerStats;
}

export interface ContextSessionMeta {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: number;
  bytes: number;
}

export interface ChatSession {
  id: string;
  /** Timestamp (ms) of the last Graph Memory snapshot persisted for this chat. */
  graphPersisted?: number;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
}
