# MeowAI

**A local, open-source AI workbench — one folder, one command, MIT licensed.**

MeowAI runs Hugging Face GGUF models on your own machine and exposes them through an OpenAI-compatible API. A built-in **Fit Engine** estimates whether each quant will run comfortably on *this* machine before you download a byte, and once downloaded, MeowAI loads, chats with, and unloads models for you. Everything — database, models, partial downloads, runtime, logs, cache, and extension definitions — lives inside **one accountable folder**.

> Status: v0.1.0. Local inference, model hub, fit engine, API gateway, artifact ledger, and web UI are implemented and tested end-to-end on macOS (Apple Silicon). See [docs/roadmap.md](docs/roadmap.md) for what is next (extra backends, tiered MoE runtime, desktop packaging).

---

## Why MeowAI

- **Truly local.** Prompts never leave your machine unless you explicitly expose the daemon on your network.
- **Honest hardware fit.** Fit Engine looks at RAM, GPU/unified memory, free disk, GGUF metadata, and MoE structure — then labels each quant *Runs great*, *Fits with offload*, *Disk-stream only*, or *Too big*, with a recommended context size.
- **One accountable root.** `MEOWAI_HOME` (default `~/.meowai`, dev `.meowai/`) holds every artifact. A SQLite ledger tracks each file from `pending → downloading → verifying → ready` (plus `interrupted`, `failed`, `missing`). Nothing is untracked: `meowai doctor` finds orphans and missing pieces; `meowai repair` reconciles.
- **Resumable downloads.** Sharded GGUF groups download sequentially into `.part` files with HTTP Range resume, progress persisted in the DB, and SHA-256 verification where Hugging Face publishes it. Files are atomically moved into place on completion.
- **Easy models, features, MCP, and skills.** Presets for uncensored and frontier models, full Hugging Face GGUF search, and CRUD management for extensions (`feature`, `mcp`, `skill`, `tool`).
- **OpenAI-compatible API with scoped keys.** One base URL for chat, completions, embeddings, and responses, authenticated with hashed bearer keys and scopes (`chat`, `models:read`, `models:download`, `extensions`, `admin`).
- **Fast where it counts.** Native Rust daemon, streaming SSE passed straight through, llama.cpp under the hood (Metal on Apple Silicon, plus CUDA/Vulkan/CPU builds).
- **Open-source only.** MIT-licensed code; llama.cpp runtime is MIT; models keep their own licenses shown in the UI.

---

## Quick start

```bash
# 1. Build the daemon, web UI, and install the llama.cpp runtime into one folder
cargo build --release -p meowd
npm install && npm run build
./target/release/meowd serve    # or: scripts/meowai setup && scripts/meowai start

# 2. Open http://127.0.0.1:18787  (the daemon serves the UI it was built next to)
```

Or use the CLI wrapper `scripts/meowai` (put `scripts/` on your `PATH`, or symlink `meowai`):

```bash
meowai setup                          # build, install llama.cpp runtime into ~/.meowai/bin/llama
meowai start                          # start the daemon in the background
meowai open                           # open the web UI
meowai presets                        # curated models (Qwen4 35B-A3B Uncensored…)
meowai search qwen4 uncensored        # search Hugging Face GGUF repos
meowai install AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
meowai install unsloth/Qwen3.5-0.8B-GGUF   # picks a quant that fits this machine
meowai load <model>
meowai ask "Explain KV caching in one paragraph."
meowai doctor
```

> Development tip: the default port is `18787` (chosen to avoid clashing with common local services). Override it with `MEOWAI_BIND=127.0.0.1:<port>` if something else uses it.
> In a repo checkout, the debug daemon stores data in `.meowai/`; release builds use `~/.meowai/`.

### Point your existing tools at MeowAI

```bash
export OPENAI_BASE_URL=http://127.0.0.1:18787/v1
export OPENAI_API_KEY=mk_...          # create one with `meowai keys create`, or from the UI
```

Works with the OpenAI SDKs, OpenCode, Continue, Cline, Aider, curl, and anything else that speaks the OpenAI HTTP API.

```bash
curl http://127.0.0.1:18787/v1/chat/completions \
  -H "Authorization: Bearer $MEOWAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

`model: "auto"` (or a model id, group id, filename, or keyword) makes the daemon load the right local model on demand.

---

## The single accountable folder

```
~/.meowai/                     (MEOWAI_HOME; dev: .meowai/)
├── bin/
│   ├── meowd                  daemon binary (when installed)
│   └── llama/                 llama.cpp runtime + libraries (installed by setup)
├── cache/                     cached Hub metadata
├── db/
│   └── meowai.db              SQLite ledger: artifacts, API keys, extensions
├── downloads/
│   └── <artifact>.part        in-flight downloads (resumable, ledger-tracked)
├── logs/
│   └── llama-server.log       engine logs
├── models/
│   └── <author>/<repo>/<file>.gguf
├── run/
│   ├── local-api-key          loopback desktop key (0600)
│   └── meowd.pid

```

**Nothing dangles.** Every model file, shard, partial download, and runtime is an artifact row in the ledger. On startup and on `doctor`, MeowAI reconciles the DB against the disk:

| Status | Meaning | What happens |
| --- | --- | --- |
| `pending` | Planned, no bytes yet | Download can start |
| `downloading` | Streamed into `.part` | Resume from bytes on disk after a crash |
| `verifying` | Bytes complete, hashing | SHA-256 checked, then atomically moved to `models/` |
| `ready` | Complete and verified | Loadable (all shards of a group required) |
| `interrupted` | Stopped or process died mid-download | `resume` / `repair` continues |
| `failed` | Error (network, size, checksum) | Error text kept in the ledger; retry resumes/restarts |
| `missing` | Ledger says ready, file is gone | Shown in `doctor`; `repair` reconciles, re-download fixes |

`meowai doctor` reports: root folder layout, ledger consistency, runtime availability, download/partial accounting, orphan `.part` files, incomplete shard groups, and free disk space. `meowai repair` reconciles the ledger, registers untracked local GGUFs under `models/`, removes orphan `.part` files, and resumes incomplete downloads.

Deleting a model removes every file of its group and cleans up empty directories, but never touches anything outside `MEOWAI_HOME`. Uninstalling is the scoped `meowai uninstall` (keeps models unless `--purge`).

---

## Fit Engine

For each variant the daemon knows the file sizes (and full GGUF metadata once the first shard is local). It estimates:

- model weights (using MoE-aware minimum footprint on unified memory machines),
- KV cache for a candidate context (`ctx × kv-per-token`),
- ~600 MiB runtime overhead and a configurable RAM reserve (`MEOWAI_RESERVE_RAM_MIB`, default 2048),
- fit against discrete VRAM in hybrid GPU mode, or unified memory, or CPU.

| Tier | Label | Behaviour |
| --- | --- | --- |
| `great` | Runs great | Fits comfortably; recommended context chosen |
| `good` | Fits with offload | Fits with careful context sizing |
| `offload` | Disk-stream only | Part lives in RAM/SSD; slow tokens, no OOM guarantee |
| `too_big` | Too big | Larger than budget; can only be attempted as streaming |

When loading, the engine decides GPU vs CPU execution automatically. GPU mode passes `--gpu-layers auto --fit on --fit-target <reserve> --fit-ctx 4096` so llama.cpp adapts to the memory actually available; CPU-only or oversized models use `--gpu-layers 0 --fit off` with tuned thread count. For sparse-MoE models that exceed free memory, the **Stream Engine** ([docs/stream-engine.md](docs/stream-engine.md)) sizes a hot-expert cache, keeps cold experts streaming directly from SSD, lazily maps Engram tables where supported, and automatically falls back to the standard profile if llama.cpp rejects a flag. Extensions, MCP servers, skills, and tools are stored in the ledger (`db/meowai.db`) and managed from the UI or API — no loose config files.

---

## What's in the box

| Area | What you get |
| --- | --- |
| **Engine** (`meow-core/engine.rs`) | Launches llama-server on a free loopback port, waits for health, proxies OpenAI requests and SSE streams, idle auto-unload (default 900 s), single loaded model at a time, clean shutdown with no orphan processes |
| **Hub** (`hub.rs`) | Hugging Face GGUF search, repo details, variant grouping (sharded GGUFs grouped, mmproj/LoRA projectors filtered), per-variant fit, resumable verified downloads, pause/resume/cancel |
| **Presets** | Qwen4 35B-A3B Uncensored, Qwen3.5 4B UNCENSORED heretic, Qwen3.5 0.8B (quick test), DeepSeek V4.1 Flash 1214, Kimi K3 |
| **Keys** (`keys.rs`) | Argon2id-hashed keys (`mk_…`), prefix lookup, scopes, revocation, last-used timestamps, loopback-only `/api/bootstrap` for the desktop |
| **Ledger** (`db.rs`, `inventory.rs`) | SQLite WAL, artifact state machine, reconcile/repair, doctor checks |
| **Extensions** | Add/edit/toggle/remove `feature`, `mcp`, `skill`, and `tool` records stored in the ledger. Ships 8 built-in agent tools (web search, web fetch, headless Chrome, open-in-browser, read/list/write files inside your home folder, shell) plus stdio MCP servers — see [docs/agent-tools.md](docs/agent-tools.md) |
| **Agent tools** (`tools.rs`) | Model-initiated tool calls during chat: DuckDuckGo search, page fetch, real headless Chrome (read/HTML/screenshot), desktop browser open, home-scoped file access, opt-in write/shell, MCP `tools/list` + `tools/call`. Bounded 4-round loop, inline tool step cards, `GET /api/tools` + `POST /api/tools/call` |
| **Web UI** (`apps/web`) | React 19 + Vite, Unsloth-style Studio outlook. Chat with streaming markdown/reasoning/tool calls, rename/delete chats, prominent model selector in the composer, Thinking & Agent tools pills, live working animation, Model Hub (library, presets, HF search, quant fit), API keys, extensions, Storage & Health/doctor/repair, Settings. Six accent themes (Unsloth default) × light/dark, keyboard ⌘/Ctrl+J |
| **CLI** (`scripts/meowai`, `meowd`) | setup, start/stop/status, models, load/unload, install, search, presets, ask, keys, endpoints, doctor, repair, backup, update, uninstall |
| **Desktop** (`apps/desktop`) | Tauri v2 shell option (see below) |

---

## Commands

```
meowai setup          Build/install runtime into the single folder
meowai start|stop|restart|status|open
meowai presets | search <query> | install <repo> [variant] | models
meowai load <model> | unload | resume [model] | remove <model>
meowai ask <prompt> [-n max_tokens] [-T temperature]
meowai keys [list|create <name> [scopes…]|revoke <id>|local]
meowai endpoints | doctor | repair | backup <zip> | update
meowai home | uninstall [--purge]
```

`meowd` is the daemon binary itself: `meowd serve` (default), `meowd doctor`, `meowd key …`, `meowd presets`, `meowd --version`.

Environment: `MEOWAI_HOME`, `MEOWAI_BIND`, `MEOWAI_LLAMA_SERVER`, `MEOWAI_HF_ENDPOINT`, `HF_TOKEN`, `MEOWAI_IDLE_UNLOAD_SECS`, `MEOWAI_RESERVE_RAM_MIB`, `MEOWAI_STARTUP_TIMEOUT_SECS`, `MEOWAI_LOCAL_BOOTSTRAP`, `MEOWAI_WEB_DIR` — see [.env.example](.env.example) and `docs/api.md`.

---

## Development

```bash
cargo test --workspace                     # 22 unit tests: fit, hardware, gguf, hub grouping, inventory, Stream planner, MCP helpers
cargo build -p meowd
npm install
npm run typecheck                          # strict TypeScript
npm run dev                                # Vite dev server proxy → daemon
npm run build                              # builds apps/web/dist, served by meowd
npm run dev:desktop                        # Tauri dev window (requires Rust + Tauri CLI)
npm run build:desktop                      # self-contained .app + .dmg (bundles meowd, UI, llama-server)
```

`build:desktop` runs [`scripts/build-desktop.sh`](scripts/build-desktop.sh): it compiles `meowd` in release, stages it as the Tauri sidecar (`binaries/meowd-<triple>`), stages the pinned `llama.cpp` runtime under `resources/llama/`, builds the web UI, and bundles everything. The desktop shell unpacks the runtime into `~/.meowai/bin/llama` on first launch (so the single accountable root still holds every file) and starts `meowd` on `127.0.0.1:18787`. On macOS the results land in `apps/desktop/src-tauri/target/release/bundle/`:

```
bundle/macos/MeowAI.app
bundle/dmg/MeowAI_0.1.0_aarch64.dmg
```

Layout:

```
crates/meow-core/       library: config, db, hardware, gguf, fit, inventory, keys, hub, engine, stream, tools, server
crates/meowd/           daemon binary + CLI
apps/web/               React 19 + Vite UI (built and served by meowd)
apps/desktop/           Tauri v2 desktop shell + bundled runtime sidecar (optional)
scripts/meowai          bash CLI wrapper
scripts/bootstrap-llama.sh
scripts/build-desktop.sh
scripts/mcp-demo-server.mjs   tiny example MCP stdio server
docs/                   architecture, API reference, extending, agent tools, Stream Engine, roadmap
.github/workflows/      CI
```

More:
- [docs/architecture.md](docs/architecture.md) — how the pieces fit, ledger design, download and engine lifecycle, security model
- [docs/api.md](docs/api.md) — REST API and OpenAI-compatible endpoints
- [docs/agent-tools.md](docs/agent-tools.md) — built-in agent tools, safety boundaries, the tool loop, and MCP servers
- [docs/stream-engine.md](docs/stream-engine.md) — running large sparse-MoE models in limited unified memory
- [docs/extending.md](docs/extending.md) — adding presets, MCP servers, skills, features, backends
- [docs/roadmap.md](docs/roadmap.md) — roadmap and research direction (tiered MoE runtime, MLX, SSD streaming)

## License

MIT © MeowAI Contributors. llama.cpp is MIT; downloaded models are subject to their own Hugging Face repositories' licenses (shown in the Hub UI).
