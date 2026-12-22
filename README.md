<div align="center">

<img src="site/assets/icon.png" width="116" alt="MeowAI logo" />

# MeowAI

**Run 35B+ frontier sparse-MoE models on a 16 GB laptop — locally, in one accountable folder.**

MeowAI is an MIT-licensed, open-source local AI workbench: a native Rust daemon with a **Stream Engine** for oversized sparse-MoE models, a **Fit Engine** that tells you what will run *before* you download, a one-click **Hugging Face GGUF hub**, an **OpenAI-compatible API** with scoped keys, built-in **agent tools + MCP**, and a modern Studio UI — desktop app and web UI. Everything it creates lives inside a single root folder (`~/.meowai`).

[![License: MIT](https://img.shields.io/badge/License-MIT-7C5CFF.svg?style=flat-square)](LICENSE)
[![Release](https://img.shields.io/github/v/release/ozrite/meowai?style=flat-square&color=34D399&label=release)](https://github.com/ozrite/meowai/releases)
[![Platform](https://img.shields.io/badge/platform-macOS%20arm64%20%C2%B7%20Linux%20%C2%B7%20Windows-0EA5E9?style=flat-square)](#install)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B-000000?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-7C5CFF.svg?style=flat-square)](CONTRIBUTING.md)
[![Stars](https://img.shields.io/github/stars/ozrite/meowai?style=flat-square&color=FBBF24&logo=github)](https://github.com/ozrite/meowai/stargazers)

[**Download for macOS**](https://github.com/ozrite/meowai/releases/latest) ·
[**Landing page**](https://ozrite.github.io/meowai/) ·
[**Docs**](docs/) ·
[**Donate ♥**](https://ozrite.github.io/meowai/#donate)

<img src="site/assets/chat.jpg" alt="MeowAI chat with Qwen4-35B-A3B Uncensored running live on the Stream Engine on a 16 GB Apple M3" width="860" />

<sub>Real screenshot: Qwen4-35B-A3B Uncensored (22.41 GB) answering on a 16 GB Apple M3 — Stream Engine live, 3.1 GB RAM still free.</sub>

</div>

---

## What is MeowAI?

MeowAI is a complete local inference studio — think *LM Studio / Unsloth Studio style*, rebuilt around three opinions:

1. **One accountable folder.** Models, partial downloads, database, runtime, logs, cache, and extension definitions are all under `MEOWAI_HOME` (`~/.meowai`, or `.meowai/` in a dev checkout). Nothing is scattered across `~/Library`, `/tmp`, or `~/.cache`. Uninstalling is removing the app; deleting everything is removing one folder.
2. **Honest fit before bytes.** The **Fit Engine** reads your actual memory, GPUs, free disk, and the GGUF's own metadata — then labels every quant *Runs great*, *Fits with offload*, *Disk-stream only*, or *Too big*, with a recommended context size.
3. **Frontier models on ordinary hardware.** The **Stream Engine** targets sparse mixture-of-experts releases (Qwen4-35B-A3B uncensored, DeepSeek V4.1 Flash, Kimi K3 class) that are far larger than RAM: hot experts stay cached on the GPU, cold experts stream straight from SSD, and large lookup tables stay lazily memory-mapped.

Created and maintained by **[Asad Rashid (@ozrite)](https://github.com/ozrite)** · MIT licensed · no telemetry · no paywall.

> **Status: v0.13.0.** Fast everything: read-aloud now streams PCM into Web Audio (~1.3 s to first sound instead of waiting for the whole WAV), and the agent answers broad list asks like "top 100 news" with a real capped 100-headline list (Google News world + top-stories feeds merged, up to 100 compact results, larger agent reply budget). Also: reliable keyless multi-provider search (DuckDuckGo HTML POST + Google News RSS + Bing sources, optional TinyFish / SearXNG), 5-round agent loop with forced final answer and auto-retry when the engine drops, unload/model-switch that drains active requests, Context Streaming Engine 2.0 (index-backed graph recall, 0.75 ms warm queries, −41% prompt tokens, 1M-token chats), 32K+ auto context on 16 GB machines, vision, PDF & DOCX attachments, dictation, orphan-proof lifecycle, lossless speculative decoding (MTP/DFlash + n-gram), Stream Engine on autopilot, machine-aware Hub search, OpenAI-compatible API, MCP, web UI and packaged desktop app — tested end-to-end on macOS (Apple Silicon, 16 GB M3). See [`CHANGELOG.md`](CHANGELOG.md).

---

---

## 🧠 Context Streaming Engine — the signature idea

Most local LLM apps stop at the model's loaded context window (or quietly forget the start of the chat). MeowAI separates **conversation memory** from **the active window**:

1. **Page** — chats and a compact temporal entity graph live on disk in `~/.meowai/context` (default memory limit 1,048,576 tokens; 2 GB budget).
2. **Keep** — the newest turns stay verbatim inside a fixed share of the prompt budget.
3. **Recall** — a 2-hop walk over the entity graph streams back the 1–3 older turns that answer your question (BM25 keyword search only as fallback), plus a short archive digest.
4. **Stream** — every reply reports `ctx … tok · … paged · … recalled · graph … ent · 2-hop · 0.7 ms`; the transcript is never truncated.

**v0.10.0 before → after** on a 4,000-message / ~646K-token archive with 8 questions: prompt tokens **13,680 → 8,049 (−41%)**, warm recall **4.86 → 0.75 ms (6.5×)**, graph append **~60 → 2.6 ms (23×)**, recalled passages **31.6 → 1.13 messages**, accuracy **7/7 both**, spurious recalls **1 → 0**.

> **Is it a new idea?** The ingredients are not — memory paging ([MemGPT/Letta](https://arxiv.org/abs/2310.08560)), temporal knowledge graphs (Zep/Graphiti), retrieval over chat history and "streaming" in the [StreamingLLM](https://arxiv.org/abs/2309.17453) sense all predate this. To our knowledge, no mainstream local GGUF studio ships this exact deterministic, embedding-free, on-device **pager + 2-hop graph recall** design; we call it the **Context Streaming Engine**. Read the algorithm, prior-art notes and the reproducible before/after benchmark in [docs/context-engine.md](docs/context-engine.md) (`scripts/ctx-bench/`).

## A real run, not a render

Measured on the author's Apple M3, **16 GB unified RAM**, 8 cores, macOS 26 — installed release build:

| Model (GGUF) | Size | Engine | Prompt eval | Decode |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B Uncensored IQ2_XXS** (uncensored frontier MoE) | **22.41 GB** | **MeowAI Stream** (`--moe-cache-mib 4778`, lazy Engram, q4 KV, ctx 8192) | 1252 tok in 19.7 s → **~63.6 tok/s** | 12 tok in 1.77 s → **~6.2 tok/s** |
| Qwen3.5-4B Uncensored Heretic Q4_K_M (starter dense) | 2.78 GB | llama.cpp full-GPU (`runs great`) | — | noticeably faster than streaming; fits entirely in RAM |

Quality warning worth saying out loud: IQ2_XXS is a very aggressive 2-bit quant. It makes 22 GB fit; keep expectations calibrated, and use a larger quant whenever you have the memory.

> **Honest caveats.** These are single early runs with a 12-token sample on one machine — directional, not a benchmark suite. Speed varies with quant, context length, thermals, RAM pressure and background apps. The 6.2 tok/s figure is the *Stream Engine* profile for a model that does not fit; small models that fit fully on the GPU are much faster and use the standard llama.cpp path. MeowAI never promises OOM-free execution. How the profile is chosen: [`docs/stream-engine.md`](docs/stream-engine.md).

---

## Features

### ⚡ Fast by default
- Native Rust daemon with SSE passed straight through — no proxy buffering, no extra hops.
- `--cache-reuse 256` is passed on every load, so follow-up turns reuse the shared prompt prefix instead of re-evaluating it.
- 24-connection ranged downloads with resume journals saturate your link.
- Per-message decode-only tokens/s and first-token latency are shown under every reply, so you always see the real speed.

### 🌊 Stream Engine — big sparse-MoE models in small memory
When a sparse-MoE model is too large to keep resident but fits on disk, MeowAI stops trying to cram it in and switches to a streaming profile:

- **Hot-expert cache on GPU** sized from memory actually free (≈ ⅓ of usable memory; 4.7 GB on a 16 GB M3) via `--moe-cache-mib`, all expert weights kept cacheable (`--cpu-moe --no-repack`, `--moe-cache-cpu-share 0`).
- **Cold experts read directly from SSD** (`LLAMA_MOE_CACHE_DIRECT_IO=1`) so streamed reads never evict the hot cache or KV state.
- **Qwen4 Engram tables** stay lazily memory-mapped (`--load-mode mmap --lazy-mode on`, `--override-tensor per_layer_token_embd=CPU`) — the reason a 22.4 GB model fits in 16 GB.
- **Quantized KV cache** (q4_0 ≤ 16 GB, q8_0 ≥ 24 GB), context auto-capped to protect the budget (8192 on 16 GB), `--gpu-layers 99 --fit off --flash-attn on`.
- **Future-aware**: automatically adds `--moe-cache-prefetch` when a newer llama.cpp runtime advertises it.
- **Never traps you**: any startup failure falls back to the standard profile automatically. Toggle with `MEOWAI_STREAM=off`; tune with `MEOWAI_STREAM_MIB` / `MEOWAI_STREAM_CTX`.
- **Lossless speculative decoding**: if the model repo publishes MTP or DFlash draft heads, MeowAI discovers them (`draftHeads`), downloads the best one as a ledger-tracked `draft` artifact in the model group (`Add speed boost` in Model Hub), and launches `--spec-type draft-mtp --spec-draft-n-max 4` (DFlash fallback `n-max 2`). Resident GPU models automatically get n-gram speculation (`--spec-type ngram-simple,ngram-cache`, `MEOWAI_SPEC_NGRAM=off` to disable). Measured on Qwen4-35B-A3B + Stream Engine: **+27% average decode, +69% on copy-heavy output**; resident 4B copy-heavy **+175%**. Details in [docs/stream-engine.md](docs/stream-engine.md#speculative-decoding--draft-heads--n-gram).

### 🖼 Vision & media in Chat

- **Images & video frames.** Attach photos (PNG/JPEG/WebP/GIF/BMP, up to 4 per message, 8 MB each) or video clips (MP4/WebM/MOV, up to 2, 40 MB each). Up to 4 timeline frames are sampled on-device into compact JPEG thumbnails and sent to a vision-capable model as multimodal `image_url` content — the video file itself is never uploaded.
- **Vision projectors (`mmproj`).** Repos publish multimodal projectors next to the GGUF weights. `GET /api/hub/model` lists them as `projectors` (ranked by quant); Model Hub cards have a **Vision** row (`Add vision` / progress / `Remove vision`) and the repo modal has an "Add vision projector" checkbox (`withProjector`). The projector is a ledger-tracked `projector` artifact; the engine passes `--mmproj <path>` and automatically falls back to text-only if llama.cpp rejects it. `LoadedInfo.vision` and the selector badge show when vision is active.
- **PDF & Word.** `.pdf` text is extracted locally with pdf.js (up to 60 pages) and `.docx` with fflate — 100% on-device, with the same trimming and keyword-retrieval budgets as other documents (6 docs, 4 MB each).
- **Honest guard.** Attaching an image or video to a running text-only model tells you to use Model Hub → **Add vision** instead of failing opaquely.

### 🧹 Orphan-proof engine lifecycle

- **Watchdog + parent death.** Every `llama-server` runs with a companion watchdog (`meowd watchdog --parent <daemon-pid> --target <llama-pid>`) that kills the server the moment the daemon disappears — even on `kill -9`. The daemon records its live PID/port in `run/engine.json`, exposes authenticated `POST /api/shutdown` for clean stops, and honors `MEOWAI_PARENT_PID` (the desktop shell passes its PID) to shut down when the app dies.
- **Boot sweep.** On startup the daemon reaps any `llama-server` recorded in a stale `run/engine.json` and any untracked process launched from its own `llama-server` binary — orphans from crashes, force-quits or older builds never linger.
- **Verified.** `osascript -e 'quit app "MeowAI"'` with a model loaded leaves **zero** `llama-server` / `meowd` / app processes; `kill -9 <meowd>` and parent-death tests both cleaned up within 1–2 s.

### 🕸 Graph Memory Engine — fast, accurate recall beyond the window

- Every chat is distilled into a compact **temporal knowledge graph** — entities (people, concepts, identifiers, acronyms, codes) linked to the turns that mention them, with co-occurrence and adjacency edges. The graph is stored next to the transcript in `~/.meowai/context/graph/<id>.json` and synced with the session (`POST /api/context/graph/{id}`).
- When a conversation outgrows the active model window, the Context Streaming Engine keeps recent turns and recalls older ones by **2-hop graph traversal** from the entities in your question, combined with BM25 lexical matching and an archive digest. No embedding model, no GPU cost: v0.10.0 adds an inverted term index + entity index and incremental updates — on a 4,000-message (~646K-token) corpus a cold graph builds in ~72 ms, warm queries resolve in **0.75 ms**, appended-message updates in **~2.6 ms**, and the pager sends **41% fewer prompt tokens** at the same 7/7 accuracy — details in [`docs/context-engine.md`](docs/context-engine.md).
- Verified: a 116-message / 101 KB chat at an 8,192-token window, asked *“What is the secret code Maya Chen’s team uses?”* — facts from two separate old turns were bridged through the graph and the model answered **APRICOT-42** (`ctx 9,192 tok · 68 paged · 3 recalled · graph 10 ent · 2-hop`, 22.8 tok/s).

### 🧠 Context Streaming Engine — long chats inside any window

- **Disk-backed chat memory.** Conversations live in `~/.meowai/context/sessions/<id>.json` (2 GB / 1,000-chat budget, atomic private writes) via `/api/context/sessions`; localStorage is only a small fast cache, so chats are no longer capped by the browser's ~5 MB limit.
- **Paged prompt working set.** When a chat outgrows the active model window, each request keeps recent turns verbatim, pages older turns to disk, recalls the most relevant earlier passages with a BM25-style ranker, and adds a compact digest of nearby turns — all fitted inside the window minus the reply reserve. The saved transcript is never truncated.
- **Tunable in Chat settings.** "Context streaming (disk-paged memory)" toggle + memory limit (default 1,048,576 tokens; 128k / 256k / 512k options) and context windows up to 1,048,576 tokens (engine clamps to memory). Each reply reports `ctx X tok · N paged · M recalled`; the footer shows a live Context stream line (active tokens, paged, recalled, memory used/limit).
- **Verified E2E on a 16 GB M3.** A 110-message (~20k-token) chat on Qwen3.5 4B at an 8,192-token window answered a question about a code buried in message #5 (`MANGO-77`) at 33.4 tok/s — 3,545 tokens in, 98 messages paged, 5 recalled.

### 🎛 Fit Engine — know before you download
- Uses RAM, available RAM, GPU/VRAM (NVIDIA, Apple unified, AMD/Intel), free disk, and GGUF metadata (architecture, layers, expert counts, KV-per-token).
- Returns tier, headline, human-readable reasoning, recommended context, and disk-space need per variant.
- Fit types: `great` · `good` · `offload` · `too_big` — shown as coloured pills across the Hub, library, chat and doctor.

### 📦 Model Hub — Hugging Face GGUF, done right
- Curated presets: **Qwen4-35B-A3B Uncensored**, **Qwen3.5-4B UNCENSORED heretic**, Qwen3.5 0.8B test model, DeepSeek V4.1 Flash 1214, Kimi K3.
- **Machine-aware search.** Every Hugging Face GGUF result is checked against the machine underneath (CPU, RAM, GPU/VRAM, free disk): repos with a quant that fits are brightened with a **★ Recommended** badge, best quant, size, parameter/MoE tags and a one-line reason; non-fitting repos are dimmed. **Best fit for this Mac first** is the default sort (with a **Recommended only** filter), and a banner tells you how many results have a recommended quant for this hardware — whichever machine the daemon runs on.
- Repo inspection with per-quant fit estimates, and the recommended variant pre-selected and marked **★ Recommended** (smallest fitting quant, or the Stream Engine profile for oversized sparse-MoE models).
- **Split shards grouped automatically**; projector, mmproj, MTP, dflash, Engram table, LoRA/adapter and auxiliary companions filtered out of the variant picker.
- **Parallel resumable downloads**: 24 ranged connections, 32 MiB chunks, on-disk JSON journal, HTTP Range resume across restarts, autosave progress, SHA-256 verification where the Hub publishes it, atomic move into `models/`.
- Pause, cancel, resume, auto-retry with backoff; the ledger knows every part.

### 🗂 One accountable folder + ledger
SQLite (WAL) ledger for every artifact, API key, and extension. Status machine:

`pending → downloading → verifying → ready` plus `interrupted`, `failed`, `missing`.

`meowai doctor` checks layout, ledger, runtime, partials, orphan `.part` files, incomplete shard groups and disk space. `meowai repair` reconciles, registers untracked local GGUFs, removes orphan partials, and resumes incomplete downloads. Deleting a model removes its whole group and cleans empty directories — never anything outside `MEOWAI_HOME`.

### 🛠 Agent tools, MCP, skills & features
- 8 built-in tool definitions (enable/disable from the UI): web search, web fetch, real headless Chrome browser (read / HTML / screenshot), open link in your desktop browser, read/list/write files inside your home folder, and run shell commands. **Write and shell are off by default.**
- Chat models can call tools during a reply: OpenAI-format `tools`, a bounded **4-round** loop, inline tool-step cards with arguments/output/duration, results fed back to the model.
- **Stdio MCP servers** as extension records (`{"command": "...", "args": [...]}`), namespaced as `mcp__<server>__<tool>`; a tiny demo server ships in `scripts/mcp-demo-server.mjs`.
- Extensions are `feature`, `mcp`, `skill`, or `tool` records stored in the ledger — add/edit/toggle/remove from the Extensions page or API.
- Details: [`docs/agent-tools.md`](docs/agent-tools.md).

### 🔌 OpenAI-compatible API with scoped keys
`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`. Works with OpenAI SDKs, OpenCode, Continue, Cline, Aider, curl — anything OpenAI-compatible. Streaming SSE passes straight through.

Scopes: `chat`, `models:read`, `models:download`, `extensions`, `admin`. Keys (`mk_…`) are Argon2id-hashed, shown once, revocable; last use is recorded. The desktop session key is loopback-protected in `run/local-api-key` (0600). `model: "auto"` (or a group id, filename, repo or keyword) loads a local model on demand.

### 🎙 Voice in & out — read aloud + dictation

- **Read aloud & auto-read.** Every finished reply has a **Read aloud** button (Stop while playing); enable **Auto-read replies** to speak new final answers. Pick any macOS **system voice** (183+ via `say -v '?'`, shown as `Name · locale`) and a **Speaking rate** (110–280). Speech **streams while `say` synthesizes** (`POST /api/voice/stream` → raw 16-bit 22.05 kHz mono PCM, played gaplessly through Web Audio): first audio arrives in ~1.3 s even for long replies, text ≤ 20 000 chars. `POST /api/voice/speak` still returns a complete WAV; if TTS is unavailable, Chat falls back to browser `speechSynthesis`.
- **Working dictation.** The **Dictate** mic pill in the composer uses browser Speech Recognition (Chrome/Edge and capable webviews) with live interim words and 12 languages, appending speech to what you already typed. When live recognition is unavailable and `whisper-cli` is installed (`~/.meowai/bin/whisper/`), Chat records with `MediaRecorder`, posts to `POST /api/voice/transcribe`, and transcribes locally via `afconvert` + `whisper-cli` — nothing leaves the machine. The desktop `Info.plist` declares microphone and speech-recognition usage strings.
- **All chat options.** Chat settings exposes **Temperature, Top P, Top K, Repeat penalty, Seed, Max reply tokens, System prompt + presets, Thinking, Agent tools, Vision, Read-aloud voice, Speaking rate, Auto-read and Dictation language** — validated, persisted and sent with every request. See [`docs/voice.md`](docs/voice.md).

### 🎨 Studio UI

- **Context streaming & memory:** context windows up to 1M tokens, on/off disk paging, 128k–1M memory limit, per-reply `paged / recalled` stats and a live Context stream footer line.

- **Rich attachments in Chat:** paperclip in the composer attaches documents (text, Markdown, code, CSV/JSON, PDF, DOCX), images and videos; thumbnails and frame chips show in the composer and bubbles, and Markdown exports list them.
React 19 + Vite + strict TypeScript, no UI framework bloat:
- Chat with streaming markdown, collapsible *Thinking* (reasoning), tool-step cards, model loading/running animation, live token/s, per-message stats, copy, regenerate, Stop.
- Chat history rail: rename (pencil or double-click), duplicate, delete with confirmation, search; export any chat as Markdown.
- Prompt presets (Default, Concise, Senior engineer, Explain simply, Editor, Analyst) and edit-and-resend on any user message.
- Prominent **model selector** in the composer; **Attach**, **Thinking**, **Agent tools**, **Dictate** and **Chat settings** (temperature, top-p, top-k, repeat penalty, seed, max tokens, system prompt/presets, vision, voice/rate/auto-read, dictation language) pills. Read-aloud on each reply.
- Model Hub, API Keys, Extensions, Storage & Health (doctor + one-click repair + ledger), Settings.
- **Six hand-tuned themes** (Unsloth-inspired default, Amethyst, Ocean, Jade, Ember, Sakura) × light/dark, `⌘/Ctrl + J` toggles mode.
- Accessible: keyboard paths, focus management, labels, reduced-motion-safe animations, responsive drawer on small windows.
- Screenshots: [Chat](site/assets/chat.jpg), [vision & media](site/assets/vision-media.jpg), [context streaming](site/assets/context-streaming.jpg) · [Model Hub](site/assets/model-hub.jpg) · [Storage & Health](site/assets/storage-health.jpg) · [Settings](site/assets/settings.jpg) · [Extensions](site/assets/extensions.jpg)

### 🖥 Desktop app + web UI + CLI
- **Tauri v2** shell bundles the `meowd` sidecar, web UI, and the llama.cpp runtime (`b13515`). First launch unpacks the runtime into `~/.meowai/bin/llama` (keeping the single-root rule), starts the daemon, and shows the app. No runtime installed on your machine is touched.
- **Web UI** is served by `meowd` itself from `apps/web/dist` (or `MEOWAI_WEB_DIR`).
- **CLI** (`scripts/meowai`): `setup · start · stop · restart · status · open · presets · search · install · models · load · unload · resume · remove · ask · keys · endpoints · doctor · repair · backup · update · uninstall`.

---

## Install

### macOS (Apple Silicon) — download
1. Grab **[`MeowAI_aarch64.dmg`](https://github.com/ozrite/meowai/releases/latest/download/MeowAI_aarch64.dmg)** from the [latest release](https://github.com/ozrite/meowai/releases) and verify it against [`SHA256SUMS.txt`](https://github.com/ozrite/meowai/releases/latest/download/SHA256SUMS.txt).
2. Open the DMG and drag **MeowAI** to Applications.
3. **First launch (unsigned build):** builds are not notarized yet, so macOS blocks a double-click downloaded from the internet. Use *System Settings → Privacy & Security → Open Anyway*, or run once:
   ```bash
   xattr -dr com.apple.quarantine /Applications/MeowAI.app
   open /Applications/MeowAI.app
   ```
4. The app starts its daemon on `http://127.0.0.1:18787` and shows the Studio. Data lives in `~/.meowai`.

Requirements for the DMG: **macOS 14+, Apple Silicon (arm64)**. The llama.cpp Metal runtime is bundled; no Homebrew, Python, or Xcode needed.

### From source (macOS, Linux, and `meowd` on Windows)
Requirements: Rust stable 1.85+, Node.js 20+ with npm, git, and for the desktop shell the [Tauri v2 prerequisites](https://tauri.app/start/prerequisites/).

```bash
git clone https://github.com/ozrite/meowai.git
cd meowai

# Option A — CLI wrapper does everything (build, runtime, model home)
scripts/meowai setup        # builds release daemon, builds web UI, installs llama.cpp runtime into ~/.meowai/bin/llama
scripts/meowai start
scripts/meowai open         # opens the web UI at 127.0.0.1:18787

# Option B — manual dev loop (uses .meowai/ as the home dir)
cargo build --release -p meowd
npm install && npm run build
./target/release/meowd serve
```

Build the packaged macOS desktop app (`MeowAI.app` + `.dmg`):

```bash
npm run build:desktop       # → apps/desktop/src-tauri/target/release/bundle/{macos,dmg}/
```

---

## Use it

### In the Studio
Open **Model Hub** → pick a preset or search Hugging Face → choose a quant (the fit pill tells you what will happen) → **Download**. When it's ready, click **Load** or just open **Chat** and send a message: if the model isn't loaded, the selector's **Live / On demand** pill shows its state and MeowAI loads it for you.

### CLI
```bash
meowai presets                          # curated models
meowai search qwen4 uncensored          # search Hugging Face GGUF
meowai install AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF   # picks a quant that fits
meowai models                           # library + status
meowai load <model>                     # load now (--ctx N to choose context)
meowai ask "Explain KV caching in one paragraph."
meowai keys create "opencode" chat models:read
meowai doctor && meowai repair
```

`meowd` itself: `meowd serve` (default) · `meowd doctor` · `meowd key …` · `meowd presets` · `meowd --version`.

### Point your existing tools at MeowAI
```bash
export OPENAI_BASE_URL=http://127.0.0.1:18787/v1
export OPENAI_API_KEY=mk_...            # API Keys page, or: meowai keys create
```
```bash
curl http://127.0.0.1:18787/v1/chat/completions \
  -H "Authorization: Bearer $MEOWAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

### Environment
`MEOWAI_HOME` · `MEOWAI_BIND` (default `127.0.0.1:18787`) · `MEOWAI_LLAMA_SERVER` · `MEOWAI_HF_ENDPOINT` · `HF_TOKEN` · `MEOWAI_IDLE_UNLOAD_SECS` (900) · `MEOWAI_RESERVE_RAM_MIB` (2048) · `MEOWAI_STARTUP_TIMEOUT_SECS` (180) · `MEOWAI_LOCAL_BOOTSTRAP` (1) · `MEOWAI_WEB_DIR` · `MEOWAI_STREAM` / `MEOWAI_STREAM_MIB` / `MEOWAI_STREAM_CTX` · `TINYFISH_API_KEY` · `MEOWAI_SEARX_URL` · `MEOWAI_SEARCH_TIMEOUT_SECS` (8) · `MEOWAI_FETCH_TIMEOUT_SECS` (15) — see [`.env.example`](.env.example).

---

## The single accountable folder

```
~/.meowai/                      MEOWAI_HOME (dev checkout: .meowai/)
├── bin/
│   ├── meowd                  installed daemon binary (when installed)
│   └── llama/                 llama.cpp llama-server + dylibs (installed by setup)
├── cache/                     cached Hugging Face metadata
├── db/meowai.db               SQLite WAL ledger: artifacts, API keys, extensions
├── downloads/<artifact>.part  in-flight ranged downloads (+ .part.json journal)
├── logs/
│   ├── meowd.log              daemon log (desktop app)
│   └── llama-server.log       engine log
├── models/<author>/<repo>/…   complete, verified GGUFs
└── run/
    ├── local-api-key          loopback desktop key (0600)
    └── meowd.pid
```

| Ledger status | Meaning | What MeowAI does |
| --- | --- | --- |
| `pending` | Planned, no bytes yet | Download can start |
| `downloading` | Ranged chunks in `<artifact>.part` | Resume from bytes on disk after a crash |
| `verifying` | Bytes complete, hashing | SHA-256 check, then atomic rename into `models/` |
| `ready` | Complete and verified | Loadable (all shards of the group present) |
| `interrupted` | Stopped or process died mid-download | Resume / repair continues |
| `failed` | Network / size / checksum error | Error kept in ledger; retry resumes or restarts |
| `missing` | Ledger says ready, file vanished | Reported by `doctor`; `repair` reconciles |

Nothing dangles: startup and `doctor` reconcile the database against the disk; `repair` fixes drift, registers untracked local GGUFs, removes orphan partials, resumes incomplete groups. Delete a model → every file of its group is removed and empty directories cleaned, never outside `MEOWAI_HOME`.

---

## How it works

```mermaid
flowchart LR
  U["Studio UI (React 19)<br/>or any OpenAI client"] -->|HTTP + API key| D["meowd · Axum (Rust)"]
  D --> L[("SQLite ledger<br/>db/meowai.db")]
  D --> H["Hub<br/>HF search · fit · ranged resumable downloads"]
  D --> F["Fit Engine<br/>RAM · GPU · disk · GGUF metadata"]
  D --> K["Agent tools + MCP<br/>8 built-ins · stdio MCP"]
  D --> E["Engine supervisor<br/>Stream Engine / standard profile"]
  E -->|spawns on a free loopback port| S["llama-server (llama.cpp b13515)"]
  S -->|OpenAI SSE| U
  H --> M[("models/ · downloads/")]
```

- **Daemon** — `crates/meow-core` is a library: `config`, `hardware`, `gguf` (dependency-free metadata parser), `fit`, `db`, `inventory` (reconcile/doctor/repair), `keys`, `hub`, `stream` (planner), `tools` (built-ins + MCP), `engine` (supervisor + SSE proxy), `server` (Axum routes). `crates/meowd` is the thin binary/CLI.
- **Request flow** — an authorized `/v1/*` call resolves the model, loads it on demand (unloading any previous model), rewrites the request to the canonical model id, and streams the response back chunk-by-chunk. Idle models auto-unload (900 s) so memory stays free for your other apps.
- **Why Rust + llama.cpp** — Rust gives fast, small, safe binaries and a single static-ish download; llama.cpp is the universal open-source GGUF runtime (Metal / CUDA / Vulkan / ROCm / CPU). MeowAI adds orchestration, fit intelligence, streaming strategy, the hub, the ledger, the API layer, the agent loop and the UI.
- **Desktop shell** — `apps/desktop` is a small Tauri v2 wrapper around the same UI + `meowd`; the public release intentionally keeps the standard OS webview so the bundle stays small.

Platforms: [`docs/platforms.md`](docs/platforms.md) (macOS verified; Linux/Windows build from source). Promotion playbook: [`docs/promotion.md`](docs/promotion.md).

More: [`CHANGELOG.md`](CHANGELOG.md) · [`docs/architecture.md`](docs/architecture.md) · [`docs/stream-engine.md`](docs/stream-engine.md) · [`docs/api.md`](docs/api.md) · [`docs/agent-tools.md`](docs/agent-tools.md) · [`docs/extending.md`](docs/extending.md) · [`docs/roadmap.md`](docs/roadmap.md)

---

## Technology stack

| Layer | What we use | Why |
| --- | --- | --- |
| Core daemon | **Rust** (stable, 2021 edition), **Tokio** async runtime, **Axum 0.8** + `tower-http` | Fast native binary, streaming, clean async HTTP |
| HTTP client | **reqwest 0.12** with **rustls** (no OpenSSL dependency), streaming bytes | Ranged Hub downloads + SSE proxying, portable builds |
| Storage | **SQLite** via **rusqlite** (bundled, WAL mode) | One portable ledger file, transactional artifact/key/extension state |
| Crypto / auth | **argon2** (Argon2id) password hashing, random `mk_…` API keys, `sha2` + `hex` for artifact checks, scoped capability checks | Keys are never stored in the clear; per-client least privilege |
| Hardware | **sysinfo** + platform probes (Metal/unified memory, NVIDIA/AMD detection) | Feed the Fit Engine with real numbers |
| GGUF parsing | Custom, dependency-free reader in `gguf.rs` | Fit estimates before the whole model exists locally |
| Inference runtime | **llama.cpp** (`llama-server`, pinned build `b13515`, MIT) with Metal / CUDA / Vulkan / CPU backends | Proven GGUF kernel coverage across GPUs and OSes |
| Streaming strategy | **MeowAI Stream Engine** (`stream.rs` → llama.cpp flags) | Hot MoE expert cache, direct-I/O cold experts, lazy Engram mmap |
| Agent tools & MCP | Built-in **Rust** tools (multi-provider web search (DuckDuckGo POST + Google News RSS + Bing direct URLs, optional TinyFish/SearXNG), streaming fetch, headless Chromium via local Chrome in `--headless=new` mode, file ops, shell) + **JSON-RPC 2.0** stdio MCP client | Local-first agentic workflows with no extra services required — see [`docs/agent-tools.md`](docs/agent-tools.md) |
| Web UI | **React 19**, **Vite 7**, **TypeScript 5.9** (strict), hand-written CSS design tokens, inline SVG icons | Instant bundle, no CSS framework bloat, six themes × light/dark |
| Desktop app | **Tauri v2** + Rust shell | Small bundle with native window; bundles daemon + web + runtime |
| Landing page | Static **HTML/CSS/JS** in `site/`, deployed by **GitHub Pages** via Actions | Loads fast, zero build step, easy to fork |
| CLI & scripts | Bash wrapper (`scripts/meowai`), `clap` inside `meowd`, `scripts/bootstrap-llama.sh` | One command to install, run and repair |
| Tests & CI | `cargo test --workspace` (fit, hardware, GGUF, hub grouping, inventory, Stream planner, MCP helpers), strict `tsc --noEmit`, GitHub Actions matrix (Ubuntu / macOS / Windows) | Confidence in every PR |

---

## Project layout

```
crates/meow-core/        Rust library: config · hardware · gguf · fit · db · inventory · keys · hub · stream · tools · engine · server
crates/meowd/            daemon + CLI binary
apps/web/                React 19 + Vite Studio UI (built → dist/, served by meowd)
apps/desktop/            Tauri v2 shell + bundled daemon/web/llama runtime
site/                    GitHub Pages landing page (screenshots + donate.json)
scripts/                 meowai CLI wrapper · bootstrap-llama.sh · build-desktop.sh · deploy-pages.sh · make-icons.py · mcp-demo-server.mjs
docs/                    architecture · api · stream-engine · agent-tools · extending · roadmap
.github/                 FUNDING.yml · docs/ci/ holds CI workflow templates (activate after granting the `workflow` scope)
```

## Development

```bash
cargo test --workspace        # Rust tests
cargo build -p meowd
npm install
npm run typecheck             # strict TypeScript
npm run dev                   # Vite dev server proxying /api,/v1,/health → daemon
npm run build                 # builds apps/web/dist
npm run build:desktop         # MeowAI.app + DMG (macOS)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution flow, release steps and house rules, and [SECURITY.md](SECURITY.md) for the threat model and private vulnerability reporting.

---

## Donate ♥

**→ [Donate on the MeowAI site](https://ozrite.github.io/meowai/#donate)** — one-click copy buttons for every wallet, plus any sponsor pages as they go live.

MeowAI is free, MIT-licensed and ad-free. Donations fund Apple Developer notarization, test hardware, model-download bandwidth and development time.

- **Crypto (live now — see [DONATE.md](DONATE.md)):**
  - **BTC (primary):** `bc1qlhjngl4q2ccs8cxx6hcgp2mjx47efdhaxnwmt3`
  - **EVM** (Ethereum · BNB · Polygon · Arbitrum · Optimism · Base · Aurora): `0x6d49Fc067cD324315F9A9812ba88E7f839ec47A3`
  - LTC · DOGE · TRON (TRC-20) · SOL are listed in `DONATE.md`.
- **GitHub Sponsors — muted for now:** the landing page intentionally shows a non-clickable “not active yet” note instead of a dead link until you activate your Sponsors page (own Stripe Connect account or a fiscal host chosen at signup). To enable it, set `githubSponsors` in [`site/donate.json`](site/donate.json) and uncomment `github:` in `.github/FUNDING.yml`.
- **Buy Me a Coffee — coming later:** `buymeacoffee.com/ozrite` is not live yet, so it isn't linked.

Always verify addresses in the repository itself (`DONATE.md` / `site/donate.json`), never from screenshots or DMs. Send only on the listed network.

A ⭐ star, a bug report, or a PR is worth just as much as a donation.

---

## Credits

**Created by [Asad Rashid](https://github.com/ozrite) — [@ozrite](https://github.com/ozrite).**
Product idea, architecture, Stream Engine, Fit Engine, daemon, model hub, agent tools, UI, design, testing and maintenance.

Built on the shoulders of open source and open weights:

- **llama.cpp / ggml** — Georgi Gerganov and contributors (MIT). The universal GGUF inference runtime that powers every generation.
- **Hugging Face** — Hub API, model hosting and the researchers/quanters who publish GGUF builds: the **Qwen team (Alibaba)** for Qwen4/Qwen3.5, **[Unsloth](https://unsloth.ai)** for quant recipes and Studio inspiration, **AtomicChat**, **dealignai**, **mradermacher**, **bartowski**, **0bserverx** and many other community quantizers; **Meta Superintelligence Labs** for the open-weights Muse Glimmer line.
- **Rust ecosystem** — tokio, axum, tower, reqwest, rusqlite, argon2, sysinfo, serde, sha2, clap, tracing and friends.
- **Frontend & desktop** — React, Vite, TypeScript, Tauri and the Tauri contributors.
- **Testers, issue reporters and everyone who runs local models on a laptop** — thank you.

Want to be listed after your first merged PR? Add yourself in the same PR (a `## Contributors` line in this section or in `CONTRIBUTING.md`).

---

## License

[MIT](LICENSE) © 2026 Asad Rashid and MeowAI Contributors.

llama.cpp is MIT licensed. Downloaded model weights are not part of MeowAI and remain subject to their own licenses on Hugging Face (shown in the Hub UI). MeowAI is an independent project and is not affiliated with or endorsed by Meta, Qwen/Alibaba, Hugging Face, ggml-org or Unsloth.

<div align="center"><sub>Made with care (and a lot of tokens) for everyone with a laptop and no API budget. 🐾</sub></div>
