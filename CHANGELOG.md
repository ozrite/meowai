# Changelog

All notable changes to MeowAI are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.13.0] — 2026-12-22

The “starts speaking in a second, lists all 100” release: streaming text-to-speech and real large news lists.

### Added
- **Streaming read-aloud** (`POST /api/voice/stream`): the daemon runs macOS `say` to a temp WAV, detects the WAV `data` offset (handles `FLLR` padding), and streams PCM chunks as the file grows; the child is killed and temp files cleaned on completion, cancel or disconnect. Chat decodes Int16 chunks and schedules them gaplessly through Web Audio. First audio for a 1260-char reply arrived at **1.66 s** (previously **12.94 s** before any sound). `GET /api/voice/voices` now reports `speakChars: 20000`; `/api/voice/speak` stays for complete-WAV callers; browser `speechSynthesis` remains the fallback.
- **True 100-item news lists**: `web_search` accepts `maxResults` up to **100**; broad news asks merge Google News **WORLD + top-stories** RSS feeds in parallel (specific asks use `search?q=… when:2d`). Google News items are compact `{title, source?, via:"google_news"}` (redirect URLs/snippets omitted) so 100 items fit in ~14 KB. Agent mode raises the reply budget to at least 6144 tokens, truncates tool output at 40 000 chars, and the agent prompt tells the model to make one search at the requested count and list **every** returned item as `Outlet — Headline`.

### Verified
- 46 Rust tests pass; strict TS + Vite build pass.
- API: `web_search "top world news today" maxResults=100` → **1.52 s**, provider `google_news`, **100 unique compact items** (Guardian, AP, BBC, … Al Jazeera), 14 227 chars JSON.
- Streaming TTS: `/api/voice/stream` 200 with `x-meowai-sample-rate: 22050`, first PCM at **1.66 s**, full 1260-char reply streamed 3.52 MB PCM (79.9 s audio) in 12.94 s.
- **Browser E2E — user’s exact prompt** (“so whats going on today, bring top 100 news from all over the world”) on 4B heretic + Agent tools On: one `web_search {"query":"top world news today","maxResults":100}` 1.4 s → categorized list with **99 `Outlet — Headline` lines** (2550 out @ 25.7 tok/s, 1m54s, no console errors, Send restored).
- Read aloud click on that 9000-char reply: `/api/voice/stream` 200 headers at **1.31 s**, `speechSynthesis.speaking === false` (custom Web Audio path active), Stop/Read aloud toggle works, 0 console errors.

## [0.12.0] — 2026-12-22

The "never cut off a reply" release: reliable keyless search + active-request-safe engine lifecycle + automatic reconnect.

### Fixed
- **Replies no longer die with “Load failed” when the engine is unloaded or crashes mid-generation.** The engine now tracks active requests with an RAII guard held from the upstream call through the full SSE stream. `unload()` and model switches drain active requests before stopping `llama-server` (30 s unload timeout, 180 s switch timeout; shutdown skips draining); the idle reaper skips busy engines. `/api/models/unload` returns `{unloaded:false,busy:true,note}` instead of killing a live reply, and deleting a model returns 409 while it is generating.
- **`web_search` keyless general search fixed** — DuckDuckGo HTML GET was challenged with HTTP 202; we now POST `html.duckduckgo.com/html/` (form `q=...&kl=us-en`), which returned 10 clean direct-URL results in 1.0–1.4 s on 5/5 test queries, with lite POST fallback. General queries prefer DuckDuckGo → Bing RSS → optional SearXNG.
- **News queries use Google News RSS** (topic WORLD / top stories for broad asks, `search?q=<q> when:2d` for specific ones), merged with up to 2 on-topic Bing News RSS direct URLs (Bing RSS was returning unrelated junk for several queries); DuckDuckGo fills in if Google fails. Google News items include `source`, `date`, `via` and a note to cite titles instead of fetching `news.google.com` redirect links.
- **`web_fetch` HTTP errors are annotated** — status ≥ 400 or empty text adds a `note` so models stop treating 401/403 blocks as page content.
- **Chat auto-recovers from engine drops** — `NetworkDropError` in the SSE client triggers one automatic `unload → load → retry` cycle with a clear "Reconnecting…" phase; if the wrap-up fails its error is surfaced; tool results sent to the model can be up to 13 000 chars (room for 25 compact search hits). Agent system prompt explains capped lists (e.g. "top 100 news" → give the best items that fit and say it is capped, never loop).

### Added
- `maxResults` up to 25 for `web_search` (default 8).
- Tests for DuckDuckGo HTML parsing, on-topic Bing filtering, Google News parse + intent/feed selection + merge dedupe — 45 Rust tests total.

### Verified
- Search API: "rust tokio select macro" → `duckduckgo`, 10 direct results, 1.24 s; "top world news today" → `google_news`, 12 items (Guardian/AP/BBC), 2.29 s; "latest AI release news" → `google_news` 12 fresh items, 1.29 s.
- Your exact prompt ("so whats i going on today, bring top 100 news from all over the world", Qwen4-35B-A3B IQ2_XXS, Agent tools): one search (1.4 s) → answer with global headlines cited by outlet, "capped list from today's headlines", no loop error.
- Concurrent unload during a 4B generation paused **19.6 s** until the reply finished (all 726 tokens, 570 words), then unloaded cleanly with HTTP 200.
- Killing `llama-server` mid-reply: a new server spawned within 1 s, the UI auto-retried and completed the answer (283 tokens) with zero errors.

## [0.11.0] — 2026-12-22

The "always searches, always answers" release: fast multi-provider web tools + a hardened agent loop.

### Added
- **Multi-provider `web_search`** — Bing News RSS is the primary provider (no key, ~0.6 s, clean XML) raced in parallel against DuckDuckGo HTML/lite and an optional SearXNG instance (`MEOWAI_SEARX_URL`). Setting `TINYFISH_API_KEY` switches to the TinyFish TinySearch API (free Hobby tier). Results carry `provider`; per-request timeout `MEOWAI_SEARCH_TIMEOUT_SECS` (default 8). Fixes the DuckDuckGo 202-challenge failure that returned zero results and made models loop.
- **Streaming `web_fetch`** — response bodies stream with a 2 MB cap (oversized pages stop early), `MEOWAI_FETCH_TIMEOUT_SECS` default 15.
- **Hardened agent loop in Chat** — up to 5 tool rounds, max 4 calls per round, duplicate `(tool, arguments)` calls skipped with a reuse note, calls beyond the per-round budget answered with a budget note, and a forced no-tools wrap-up round so the model always turns gathered results into a final answer. `AGENT_SYSTEM` gained efficiency rules (no duplicate calls, batch parallel searches, stop when answered).

### Verified
- 40 Rust tests pass (4 new search-provider tests); strict TS + Vite build pass.
- API: `web_search` → provider `bing`, 5 clean results in 1.53 s (was: DDG 202 → 0 results); `web_fetch` 0.52 s.
- Browser, 4B Qwen3.5 heretic, Agent tools On: 1 `web_search` (1.2 s) → 2-bullet tech-news answer with sources, 116 out at 29.6 tok/s.
- Browser, **Qwen4-35B-A3B IQ2_XXS** (the original failing prompt "What is the latest world news today?"): 3 tool steps (`web_search` 1.7 s, `web_search` 1.2 s, `web_fetch` BBC world 0.5 s) → 3 world-news bullets with source names, 229 out at 22.7 tok/s, no loop error.

## [0.10.0] — 2026-12-22

The "leaner, faster context" release: Context Streaming Engine 2.0.

### Changed
- **Graph recall is now index-backed** — inverted postings (`termTurns`) for direct term scoring and an `entityIndex` hash map for entity seeding replace full scans of every message and re-splitting of every entity key. Warm query time dropped **4.86 ms → 0.75 ms (6.5×)** on a 4,000-message corpus.
- **Incremental graph updates** — appending messages extends the cached graph in O(new messages) instead of rebuilding: **~2.6 ms** per appended message vs ~60 ms before (**≈23×**); edited or rewound history still triggers a full rebuild.
- **Tighter prompt budgets + precision gate** — recent share 62% → 58%, recall share 36% → 24%, digest ≤10% → ≤5%, and only graph hits scoring above `max(0.7, top×0.28)` (max 8 passages) are recalled. At the same 7/7 accuracy on the 4,000-message bench, **active prompt tokens fell 41%** (13,680 → 8,049 at a 16K budget), recalled passages per question went **31.6 → 1.13**, and spurious recall on an unrelated question went **1 → 0**.
- Reply meta and the composer footer now show recall latency (`· 0.7 ms`) and graph mode (`indexed` / `incremental`).
- New [`docs/context-engine.md`](docs/context-engine.md) with the algorithm, benchmark table and reproduction steps (`scripts/ctx-bench/bench.mjs`).

### Verified
- Benchmark: 4,000 messages (~646K tokens), 8 questions, 3 budgets — see table above; one-time cold build cost +7% (67.5 → 72.2 ms) for the indexes.
- `npm run typecheck` + Vite build pass; Rust test suite unchanged and green.

## [0.9.0] — 2026-12-22

The "Graph Memory Engine" release: conversation memory becomes a compact knowledge graph, so long chats stay fast, accurate and unconstrained.

### Added
- **Graph Memory Engine (`apps/web/src/graphMemory.ts`).** Every conversation is distilled into a small temporal knowledge graph: turns are linked to the entities they mention (capitalized names, acronyms, identifiers like `APRICOT-42`, emails, URLs, numbers) with co-occurrence and adjacency edges. The graph snapshots next to the transcript in `~/.meowai/context/graph/<id>.json` (atomic 0600 writes, deleted with the session) via `POST /api/context/graph/{id}` and re-hydrates with the session (`GET /api/context/sessions/{id}` includes `graph`).
- **Graph-aware recall in the Context Streaming Engine.** When a chat outgrows the active model window, the pager keeps recent turns and recalls older passages with **2-hop graph traversal** from the entities in your question (question entity → linked entities → linked turns), plus BM25 lexical matching and an archive digest. Replies show `graph N ent · 2-hop`; the composer foot shows `Context stream: … · N paged to disk · M recalled via graph (N ent · E links · 2-hop)`.
- **Measured / verified:** 116-message, 101 KB chat at an 8,192-token window; *"What is the secret code Maya Chen's team uses?"* → facts from two separate old turns linked through the graph → model answered **APRICOT-42** (`ctx 9,192 tok · 68 paged · 3 recalled · graph 10 ent · 2-hop`, 22.8 tok/s). Node benchmarks: 4,000-message graph build 110 ms, query 10.5 ms; unrelated questions don't pull unrelated facts. 36 Rust tests, strict TS + Vite build pass.
- Landing page: new "Graph Memory Engine" feature card and chat screenshot.

### Changed
- Version 0.9.0 across daemon, CLI, web UI, desktop shell and installers.

## [0.8.0] — 2026-12-22

The "Context Streaming Engine" release: chat memory is paged through disk so conversations up to **1M tokens** keep working inside any model window.

### Added
- **On-disk chat session store (`~/.meowai/context/sessions/<id>.json`).** New `context.rs` store (2 GB / 1,000 sessions budget, atomic private writes) and `/api/context/sessions` REST routes (`GET` list, `GET`/`PUT`/`DELETE /{id}`, `POST` bulk). The web store now two-way syncs with the daemon (`hydrateFromDaemon`, debounced `flushSync`); localStorage is only a fast cache for small chats.
- **Client-side context pager (`apps/web/src/contextPager.ts`).** When a conversation outgrows the active model window: the latest turns stay verbatim (~64% of the prompt budget), older turns page to disk and the most relevant passages are recalled by a BM25-style keyword ranker (~30%), plus a compact digest of nearby turns in any remaining budget. Every request fits the active window minus a reply reserve; nothing is truncated from the saved transcript (memory limit default 1,048,576 tokens; options 128k–1M).
- **Chat settings: "Context streaming (disk-paged memory)"** — on/off toggle and conversation memory-limit select; Context window options extended to 262,144 / 524,288 / 1,048,576 tokens (the engine clamps to what memory allows); reply tokens default 2,048. Each reply reports `ctx X tok · N paged · M recalled`, and the composer footer shows a live Context stream line.

### Verified
- E2E on a 16 GB M3 with Qwen3.5 4B heretic at an 8,192-token window: a 110-message (~20k-token) chat answered a question about a code buried in message #5 (`MANGO-77`) — 3,545 in · 19 out · 33.4 tok/s, 98 messages paged, 5 recalled, 0 console errors.
- Pager unit run: 160 messages / 48,516 tokens vs a 13,000-token budget → 37 kept, 123 paged, 10 recalled, 12,074 active tokens. 36 Rust tests pass.

## [0.7.0] — 2026-12-21

The "big context on 16 GB" release.

### Fixed
- **Qwen4 (and every Stream Engine MoE) was limited to an 8,192-token context window on 16 GB machines**, so any sizeable prompt failed with `request (N tokens) exceeds the available context size (8192 tokens)`. The Stream Engine now auto-selects **32,768 tokens under 24 GB**, **65,536 tokens on 24–48 GB** and **131,072 tokens on 48 GB+** — still KV-capped for the machine and model. On a 16 GB M3, Qwen4-35B-A3B IQ2_XXS loads with **32,768 tokens** (verified: a 4,978-token prompt answered at 123.6 tok/s prompt eval, single-token reply in 40.6 s). Explicit requests above the KV budget are clamped honestly (65,536 → 50,972 on 16 GB).
- Changing **Context window** in Chat settings reloads the model with the new window (phase “Resizing context…”), with reload-loop protection when the engine clamps a request.
- Context-overflow errors now explain how to fix it (raise Context window or start a new chat) instead of a raw engine message.

### Added
- **Context window selector** in Chat settings: Auto (largest safe window for this machine) or 8,192 / 16,384 / 32,768 / 65,536 / 131,072 tokens — persisted in the browser.
- **Max reply tokens** default raised from 1,024 → **2,048**; options now 512 … 16,384. Saved settings still holding the old 1,024 default are migrated automatically.
- Model Hub fit line tells you when the Stream Engine auto-enlarges context (32,768 on 16 GB machines).

### Changed
- Version 0.7.0 across daemon, CLI, web UI, desktop shell, installers and landing page.

## [0.6.1] — 2026-12-21

The dictation reliability patch.

### Fixed
- **Dictation text no longer reappears after sending.** Pressing Send while the mic was listening could let the browser's asynchronous final `onresult` (or a pending MediaRecorder transcription) fire after the composer was cleared and write the old words back into the message box. Chat now tags every dictation session with a monotonic id: Send aborts recognition and invalidates the session so late results are ignored, while a manual stop still keeps the final words.
- Starting a new chat or switching chats while dictating now stops the microphone cleanly and discards stale results.

### Changed
- Version 0.6.1 across daemon, CLI, web UI, desktop shell and installers.

## [0.6.0] — 2026-12-21

The "voice in & out + every chat knob" release.

### Added
- **Read aloud (text-to-speech).** Every finished assistant reply has a **Read aloud** button (click again to Stop). Turn on **Auto-read replies** to speak new final answers automatically.
  - Voices come from your macOS system voices (`say -v '?'`, typically 183+ including Samantha, Daniel, Albert, Aman, Piya, Montse, …), selectable by `Name · locale`, with a **Speaking rate** slider (110–280, default 185).
  - New daemon endpoints: `GET /api/voice/voices` (`{tts, voices, speakChars, whisper}`), `POST /api/voice/speak` (`{text, voice?, rate?}` → `audio/wav`, PCM 16-bit mono 22.05 kHz; text ≤ 5000 chars), `POST /api/voice/transcribe` (`{audio, language?}` → `{text}`). Scope `chat`.
  - Playback uses `Audio` + WAV from the local daemon; if TTS is unavailable or playback fails, Chat falls back to browser `speechSynthesis` automatically.
- **Working dictation in Chat.** New **Dictate** mic pill in the composer toolbar (pulsing red dot + Listening… + live interim words + footer note “Listening… speak now. Press the mic again to stop.”). Spoken text appends to whatever is already typed.
  - Primary: browser Speech Recognition (`SpeechRecognition` / `webkitSpeechRecognition`) with a **Dictation language** select (12 locales: en-US, en-GB, en-IN, ur-PK, hi-IN, ar-SA, es-ES, fr-FR, de-DE, pt-BR, zh-CN, ja-JP).
  - Offline fallback: when live recognition is unavailable and `whisper-cli` is installed (`~/.meowai/bin/whisper/` or `MEOWAI_WHISPER_CLI`), Chat records with `MediaRecorder` and posts the clip to `/api/voice/transcribe`, which converts to 16 kHz mono WAV via `afconvert` and runs `whisper-cli` locally. The Voice box shows `· whisper ready` when found.
  - Desktop `Info.plist` now declares `NSMicrophoneUsageDescription` and `NSSpeechRecognitionUsageDescription`; clear guidance is shown for permission errors or unsupported browsers.
- **All chat options in Chat settings.** Sampling grid adds **Top P** (0.05–1), **Top K** (off/10/20/40/64/100), **Repeat penalty** (1.0–1.5), **Seed** (`-1` random or fixed), alongside Temperature, Max reply tokens, System prompt + 6 presets. Behavior: **Thinking**, **Agent tools**, new **Vision** checkbox (turn vision off to block images & video frames in requests). Voice: voice picker, speaking rate, auto-read, dictation language. All persisted in `meowai.chatSettings`, validated on load, and sent to `/v1/chat/completions` (`top_p`, `top_k`, `repeat_penalty`, `seed`).
- **Docs:** new [`docs/voice.md`](docs/voice.md) covering read-aloud, dictation, offline whisper install, permissions, privacy notes, all options and the voice API.

### Changed
- Version 0.6.0 across daemon, CLI, web UI, desktop shell and installers; landing page gains the "Voice in & out" feature card.

## [0.5.0] — 2026-12-21

The "vision, video & zero orphans" release.

### Added
- **Images and video frames in Chat.** Attach photos (PNG/JPEG/WebP/GIF/BMP, up to 4, 8 MB each) or video clips (MP4/WebM/MOV, up to 2, 40 MB each). Video frames are sampled on-device (up to 4 timeline frames) into compact JPEG thumbnails and sent with your question as OpenAI-style multimodal `image_url` content. Bubbles show thumbnails and a `▶ Video` poster; composer chips can be removed before sending; Markdown export lists images/videos.
- **Vision projectors (`mmproj`).** `GET /api/hub/model` now lists `projectors` ranked by quant (`Vision projector Q8_0`, …). Endpoints `POST /api/models/projector` and `POST /api/models/projector/remove` download/remove a ledger-tracked `projector` artifact for a model group. Engine launches `llama-server` with `--mmproj <path>` (only on attempt 1; if llama.cpp rejects the projector the load retries text-only automatically), and `LoadedInfo.vision` / `GET /api/models` `projector` expose it. Model Hub cards gain a Vision row (`Add vision` / progress / `Remove vision`); the repo modal has an "Add vision projector" checkbox and download passes `withProjector`.
- **PDF and DOCX documents.** `.pdf` text is extracted locally with pdf.js (up to 60 pages) and `.docx` with fflate (reads `word/document.xml`) — both stay 100% on-device and follow the existing retrieval/trimming budgets.
- **Guardrail + live badge.** Attaching media to a text-only running model tells you to use Model Hub → Add vision (and opens it) instead of an opaque engine error; the selector shows `vision (mmproj-….gguf)` when a projector is loaded.
- **Orphan-proof engine lifecycle.** Every `llama-server` gets a companion watchdog (`meowd watchdog --parent <daemon> --target <llama>`) that kills it if the daemon vanishes — even on `kill -9`. `run/engine.json` records the live PID/port; on boot the daemon reaps stale recorded servers and any untracked llama-server from its own runtime. The desktop shell passes `MEOWAI_PARENT_PID`, waits for graceful daemon shutdown on exit and sweeps leftovers; authenticated `POST /api/shutdown` gives CLI/tests a clean path. Verified with hard-kill, parent-death and full app-quit tests (zero leftover processes).

### Changed
- Chat attachment limits and accept list now include PDF, DOCX, images and video.
- Version 0.5.0 across daemon, CLI, web UI, desktop shell and installers; landing page updated with the vision/media card and screenshot.

## [0.4.0] — 2026-12-21

The "bring your own documents + runs everywhere" release.

### Added
- **Local document attachments in Chat.** Attach plain text, Markdown, code, CSV/TSV, JSON/JSONL,
  YAML/TOML, logs, HTML/CSS, configuration and subtitle files (up to 6 files, 4 MB each) to any
  message with the new **Attach** button in the composer.
  - Files are read in the browser; large files are trimmed (80k characters per file, 160k per
    message) and long documents get **on-device keyword retrieval** — only the most relevant
    excerpts are sent to your local model (latest turn up to 12k characters, earlier turns 2.5k).
  - Attachment chips show in the composer (remove before sending) and on the sent message; export
    to Markdown lists them. Nothing is uploaded anywhere: the text goes only to your local
    `llama-server` as part of the prompt.
- **Universal / cross-platform groundwork**: new [`docs/platforms.md`](docs/platforms.md) support
  matrix and per-OS build steps (macOS verified; Linux/Windows from source, CI template runs the
  test suite on Ubuntu, macOS and Windows); `scripts/bootstrap-llama.sh` now maps Windows
  x64/arm64 CPU runtime assets (`llama-<build>-bin-win-cpu-*.zip`) and extracts `.zip` archives.
- Landing page: new "Chat with your documents, locally" feature card and platform notes.

### Changed
- Version 0.4.0 across daemon, CLI, web UI, desktop shell, installers and landing page.

## [0.3.0] — 2026-12-21

The "faster by design" release: lossless speculative decoding built into every load path, verified on 16 GB hardware.

### Added
- **Draft-head (speculative decoding) support for Stream Engine models.** Qwen4-family repos publish MTP / DFlash draft heads; MeowAI discovers them from the repo file list (ranked MTP first, then DFlash, then best quant), downloads them as ledger-tracked `draft` artifacts in the model group, and launches llama.cpp with `--spec-type draft-mtp --spec-draft-model … --spec-draft-n-max 4` (or `draft-dflash … n-max 2` as fallback).
  - Measured on Apple M3 16 GB, Qwen4-35B-A3B IQ2_XXS (Stream Engine): **+27% average decode** (prose +27%, code +27%, copy-heavy +69%); sample run 8.6 → 11.0 tok/s.
  - New endpoints: `POST /api/models/draft` `{groupId, filename?}` (download/attach the best or a specific draft head), `POST /api/models/draft/remove` `{groupId}`. `POST /api/hub/download` accepts `withDraft: true`. `GET /api/hub/model` returns `draftHeads`; `GET /api/models` adds `draft` and `withDraft` per group; `LoadedInfo` adds `spec`.
  - Model Hub: **Add speed boost** row on library cards (progress while downloading, Remove boost), "Also download speed-boost draft head" checkbox in the repo modal, draft listed in Files.
  - Chat shows the active boost next to the model name ("MTP draft boost", "DFlash draft boost").
- **Automatic n-gram speculative decoding for resident models.** Standard GPU loads pass `--spec-type ngram-simple,ngram-cache` (disable with `MEOWAI_SPEC_NGRAM=off`): prose unchanged, code +1–23%, copy/repetitive output +71–175% in the sandbox sweep; Chat shows "n-gram boost".
- Engine draft selection prefers MTP over DFlash and higher-quality draft quants (Q8_0 > Q6_K > …).

### Changed
- Inventory, reconcile, doctor and delete treat `kind = "draft"` artifacts as first-class ledger entries — never counted as models, removed with their group, downloadable/resumable like any other artifact.
- Version 0.3.0 across daemon, CLI, web UI, desktop shell, installers and landing page.

### Notes
- Sandbox research: `draft-mtp` n=4 beat `draft-dflash` n=2 (which was inconsistent); n-gram speculation hurt Stream models (−9…−27% on prose/code), so n-gram is enabled only for resident (non-streaming) models. Speculative decoding is lossless — the draft proposes, the target model verifies every token.

## [0.2.0] — 2026-12-20

The "knows your machine" release: the Model Hub now scores every Hugging Face search result against the hardware the daemon is running on, and Chat gains the day-to-day tools people expect from a serious local AI studio.

### Added
- **Machine-aware Model Hub search.** Every Hugging Face GGUF result is enriched (concurrently, cached) with the best variant for the current machine: fit tier, best quant, total size, parameter count, MoE flag, a suitability score (0–100), a `recommended` flag and a one-line reason. Sparse-MoE models that exceed memory are still recommended when the Stream Engine can run them.
  - `GET /api/hub/search` now returns `{ items, query, recommendedCount, machine }`; each item carries `fit`, `bestVariantKey`, `bestVariantLabel`, `bestVariantBytes`, `variantCount`, `paramsB`, `isMoe`, `recommended`, `suitability`, `recommendation`.
  - `GET /api/hub/model` now returns `recommendedVariantKey`.
  - New `recommended` (default `true`) and `sortByFit` query flags.
- **Recommended-first Model Hub UI.** Search results show a hardware banner ("N of M repos have a quant recommended for this Mac — checked against …"), brightened **★ Recommended** cards with fit pill, best quant, size, params/MoE pills and the reason; non-fitting repos are dimmed. New **Best fit for this Mac first** (default on) and **Recommended only** filters. The repo modal pre-selects the recommended variant and marks it **★ Recommended**.
- **Chat studio tools.**
  - **Prompt presets**: Default, Concise, Senior engineer, Explain simply, Editor, Analyst — one click fills the system prompt.
  - **Edit & resend** any user message inline (Enter resends, Esc cancels); the tail is replaced with the edited prompt and a fresh reply.
  - **Duplicate chat** and **Export chat** as Markdown.
- `CHANGELOG.md`, refreshed README with v0.2.0 highlights, and updated landing page (`site/`).
- `scripts/deploy-pages.sh` for publishing the landing page to GitHub Pages.

### Changed
- Hub search API adds a `recommended` flag and returns enrichment metadata; existing clients that only read `items[].id/author/tags/...` keep working.
- Version bumped to 0.2.0 across the daemon, CLI, web UI, desktop shell and installers.

### Performance
- **KV cache reuse**: every model load now passes `--cache-reuse 256` to llama.cpp, so follow-up turns reuse the shared prompt prefix instead of re-evaluating it.
- Recommendation logic prefers the smallest quant that fits (or the smallest oversized MoE when streaming), keeping downloads and startup fast.
- Hub search enrichment fetches repo details concurrently (up to 8 at a time) and caches them for 10 minutes.

### Fixed
- Recommended variant pill and pre-selection now appear in the repo modal (stale-daemon issue resolved by rebuild/restart).
- Earlier in the 0.1.x line: model switcher selection survives polling, externally loaded models are adopted, tokens/s is decode-only, doctor counts only model artifacts, reconcile no longer clobbers active downloads.

## [0.1.0] — 2026-12-20

First public release.

### Added
- **MeowAI daemon (`meowd`)** — Axum/Rust control plane on `127.0.0.1:18787` with an OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`), SSE streaming passthrough, scoped Argon2id-hashed API keys (`chat`, `models:read`, `models:download`, `extensions`, `admin`), loopback-only desktop bootstrap key.
- **Fit Engine** — estimates weights, KV cache, overhead and memory budget from hardware + GGUF metadata and labels every quant *Runs great*, *Fits with offload*, *Disk-stream only* or *Too big*.
- **Stream Engine** — for oversized sparse-MoE models: sizes a hot-expert cache on GPU, keeps cold experts streaming from SSD with direct I/O, lazily maps Engram tables, quantized KV cache, adaptive context, automatic fallback to the standard llama.cpp profile. Verified on a 16 GB M3 with Qwen4-35B-A3B Uncensored IQ2_XXS (22.41 GB): 63.6 tok/s prompt eval, 6.2 tok/s decode.
- **Model Hub** — Hugging Face GGUF search and presets, per-quant fit, variant grouping with auxiliary file filtering (LoRA, mmproj, mtp, dflash, engram, imatrix), **24-connection ranged resumable downloads** with a `.part.json` journal, SHA-256 verification, pause/resume/cancel and auto-resume.
- **One accountable folder** — `MEOWAI_HOME` (`~/.meowai`) holds models, partial downloads, runtime, SQLite ledger, logs, cache and extension definitions. `doctor` / `repair` reconcile ledger and disk; no dangling partial files.
- **Agent tools & MCP** — 8 built-in tools (web search, web fetch, headless Chrome browser, open in desktop browser, read/list/write files under home, shell command) plus stdio MCP servers, bounded 4-round tool loop in chat with inline tool cards, `GET /api/tools` + `POST /api/tools/call`.
- **Studio UI** — React 19 + Vite Unsloth-style outlook: chat with streaming markdown/reasoning/tool calls, live working animation, rename/duplicate/delete chats, prominent model selector in the composer, Thinking & Agent tools pills, prompt presets, Model Hub, API keys, Extensions, Storage & Health, Settings; six accent themes × light/dark.
- **CLI (`meowai`) & desktop app** — setup/start/stop/models/install/search/presets/ask/keys/doctor/repair/backup/update/uninstall; Tauri v2 macOS app bundling `meowd`, the web UI and llama.cpp b13515 runtime (DMG).
- **Landing page & docs** — https://ozrite.github.io/meowai/ and `docs/` (architecture, API, agent tools, Stream Engine, extending, roadmap).

[0.4.0]: https://github.com/ozrite/meowai/releases/tag/v0.4.0
[0.3.0]: https://github.com/ozrite/meowai/releases/tag/v0.3.0
[0.2.0]: https://github.com/ozrite/meowai/releases/tag/v0.2.0
[0.1.0]: https://github.com/ozrite/meowai/releases/tag/v0.1.0
