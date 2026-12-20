# Changelog

All notable changes to MeowAI are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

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

[0.2.0]: https://github.com/ozrite/meowai/releases/tag/v0.2.0
[0.1.0]: https://github.com/ozrite/meowai/releases/tag/v0.1.0
