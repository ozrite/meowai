# Architecture

MeowAI is a **local-first inference workbench**: a Rust control-plane daemon, a
React UI that runs in any browser or the desktop shell, and `llama.cpp` as the
universal GGUF runtime. Everything is MIT-licensed.

```
┌──────────────────────────── apps/web (React 19 + Vite) ────────────────────────────┐
│  Chat  ·  Model Hub (presets, search, quant picker)  ·  API keys  ·  Extensions   │
│  Activity (ledger, doctor, repair)  ·  Settings (themes, endpoint)  ·  Pulse panel │
└───────────────────────────────────────┬────────────────────────────────────────────┘
                                        │ same-origin HTTP / SSE  (or http://127.0.0.1:18787)
┌───────────────────────────────────────▼─────── crates/meowd ────────────────────────┐
│ REST admin API (/api/*)  ·  OpenAI-compatible gateway (/v1/*)  ·  single-page app   │
└───────────────────────────────────────┬────────────────────────────────────────────┘
                                        │
┌───────────────────────────────────────▼─────── crates/meow-core ────────────────────┐
│ keys      scoped API keys, argon2id hashes, local desktop session key               │
│ hub       Hugging Face search/inspect/download: split-shard groups, resume, sha256  │
│ engine    model lifecycle: spawn/stop llama-server, load/unload, idle auto-unload   │
│ fit       Fit Engine: will this model run well on THIS machine?                     │
│ gguf      metadata-only GGUF reader (no tensor load) for precise fit estimates      │
│ hardware  RAM/VRAM/cores/disk snapshot (sysinfo + macOS vm_stat fallback)           │
│ inventory ledger ↔ disk reconciliation, orphan/incomplete detection, repair         │
│ server    axum routes, auth middleware, SSE proxy, OpenAI compat, static UI         │
└───────────────────────────────────────┬────────────────────────────────────────────┘
                                        │ child process on a free loopback port
┌───────────────────────────────────────▼────────────── .meowai/bin/llama ────────────┐
│ llama-server (llama.cpp b13515+) — GGUF, Metal/CUDA/Vulkan/ROCm/CPU, MoE offload,   │
│ --fit auto sizing, --jinja chat templates, OpenAI-compatible /v1                    │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

## One accountable root folder (`MEOWAI_HOME`)

| Path | Purpose |
| --- | --- |
| `db/meowai.db` | SQLite ledger: API keys, artifacts, extensions |
| `models/<repo>/<file>.gguf` | Ready model files (and split shards) |
| `downloads/art_xxx.part` | In-flight and resumable partial downloads |
| `bin/llama/` | llama.cpp runtime downloaded by `meowai setup` |
| `bin/meowd` | (installed builds) the daemon binary |
| `logs/` | `llama-server.log`, `meowd.log` |
| `cache/` | Hub metadata cache |
| `run/` | `local-api-key`, `meowd.pid` |

Nothing lives outside this folder. Uninstalling (`meowai uninstall --purge`)
removes it entirely. A dev checkout defaults to `./.meowai`; installed builds
default to `~/.meowai`. Override with `MEOWAI_HOME`.

### The artifact ledger

Every managed file is a row in `artifacts`:

| Column | Meaning |
| --- | --- |
| `id`, `kind` | `art_*`; `model` or `runtime` |
| `group_id`, `group_order` | artifacts that form one model (all shards of a quant) |
| `rel_path` | path **relative to the home** (never absolute) |
| `url`, `expected_bytes`, `downloaded_bytes`, `sha256` | provenance + integrity |
| `status` | `pending` → `downloading` → `verifying` → `ready` (or `interrupted`, `failed`, `missing`) |
| `error` | last failure reason, shown in the UI |

Rules the system enforces:

- A partial file is created in `downloads/` and its row is written **before**
  bytes start flowing. The status is updated at most once per second, so a crash
  leaves a truthful `downloading` row that `reconcile` turns into `interrupted`.
- Resuming sends HTTP `Range: bytes=<part-len>-`. If the server ignores the
  range the part is restarted from zero; if the file already matches
  `expected_bytes`, only the checksum runs.
- After completion, SHA-256 is computed against the Hugging Face LFS hash (when
  provided) before the file atomically moves into `models/`. A mismatch is
  `failed` and can be retried; the bad bytes are never kept.
- At startup and whenever `GET /api/doctor` or `POST /api/repair` runs:
  - `ready` rows whose file vanished become `missing` (recoverable via resume);
  - `downloading` rows without a live task become `interrupted`;
  - `.part` files in `downloads/` without a row are reported as orphans and
    removed by repair;
  - GGUF files placed in `models/` by hand are adopted into the ledger;
  - a `bin/llama/llama-server` runtime is registered as a runtime artifact.
- `POST /api/models/delete` removes the group's files, then prunes empty
  directories up to `models/`. Paths always resolve inside the home.

## Fit Engine

`meow-core::fit::estimate` answers "can this run well here?" before a single
byte is downloaded. Inputs: hardware snapshot (RAM, GPU/VRAM or Apple unified
memory, cores, free disk), model bytes, KV-cache-per-token estimate (from GGUF
metadata when available: layers × kv heads × head dim × bytes/element), and the
configured safety reserve (default 2048 MiB).

| Tier | Meaning | Runtime plan |
| --- | --- | --- |
| `great` | Model + KV + headroom fit in fast memory | GPU layers `auto`, full context |
| `good` | Fits with a smaller context window | GPU layers `auto`, reduced context |
| `offload` | Exceeds fast memory; fits in system RAM or must stream from SSD | Partial GPU layers, CPU MoE offload; honesty about speed |
| `too_big` | Exceeds the safe budget even offloaded | Warns the user; still offered with clear expectations |

On unified-memory Macs the budget is a share of total RAM minus the reserve
(other apps need memory too). On discrete GPUs the GPU budget is VRAM minus a
margin, with system RAM as a second tier.

The estimate is explicitly an estimate: the engine passes `--fit on` to
llama.cpp with `--fit-target <reserve MiB>`, so the runtime's own allocator
makes the final call. On CPU-only machines the engine uses `-ngl 0 --fit off`.
After load, the real context size from llama-server is shown in the UI.

**Honest limits.** A 2.8T-parameter model (Kimi K3) cannot live in 16 GB and
MeowAI says so. Disk-streaming MoE inference via mmap works but is
seconds-per-token; the roadmap describes the tiered runtime work (expert
prefetch, speculative decoding, KV quantization) that narrows the gap.

## Engine lifecycle

- One model is loaded at a time. `POST /api/models/load` unloads the previous
  one first, so memory is never double-booked.
- llama-server binds `127.0.0.1` on an ephemeral port, `--alias` is the group
  id, `--jinja` enables each model's chat template, `--no-webui` disables the
  bundled llama.cpp UI, `--metrics` exposes Prometheus metrics.
- Startup waits for `/health`. Early exit returns the tail of the log.
- An idle sweep every 30 s unloads a model unused for `MEOWAI_IDLE_UNLOAD_SECS`
  (default 900, `0` disables). Graceful shutdown also unloads, so no orphan
  `llama-server` survives the daemon.

## OpenAI-compatible gateway

`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/v1/responses` proxy to the loaded llama-server. The request
`model` may be a group id, a repo id, a filename, a quant label, or `auto`
(most recently ready model). If the resolved model is not loaded it is loaded
on demand — including for streamed responses. SSE chunks are passed through
unmodified, including `reasoning_content` and tool calls. Tokens are authorized
with scoped API keys.

## API keys and scopes

`mk_<prefix>_<secret>` tokens; only an argon2id hash is stored. Scopes:
`chat`, `models:read`, `models:download`, `extensions`, `admin` (implies all).

- The desktop UI obtains a loopback-only session key from `GET /api/bootstrap`
  (allowed for `127.0.0.1`/`::1`, can be disabled with `MEOWAI_LOCAL_BOOTSTRAP=0`).
- External apps get keys created in **API keys**; the secret is shown once.
- Revocation takes effect immediately and keeps the audit row.

## UI

React 19 + TypeScript + Vite, no component framework. Five accent themes
(Amethyst, Ocean, Jade, Ember, Sakura) × dark/light modes, persisted in
`localStorage` and applied through `data-theme` / `data-mode` on `<html>`.
Keyboard: `⌘/Ctrl+J` toggles mode. Markdown is rendered by a small in-repo
renderer that builds React nodes (no raw HTML injection).

## Desktop shell

`apps/desktop` is a Tauri 2 wrapper: it starts `meowd`, shows the built web UI
in a native window, and stops the daemon on exit. The same UI also runs in any
browser against a running daemon.

## Zero-orphan process lifecycle

A local inference daemon must never outlive the app as a hidden memory hog. MeowAI enforces this at four layers:

1. **Watchdog companion** — after spawning `llama-server` the engine spawns `meowd watchdog --parent <daemon-pid> --target <llama-pid>` (a separate tiny process). It polls the parent; if the daemon dies for any reason (including `SIGKILL`), it sends `SIGKILL` to `llama-server` and exits. When the target exits normally the watchdog notices and exits too.
2. **Ledger of live processes** — `run/engine.json` holds `{pid, llama_pid, port, group_id, started_at}` while a model is loaded. It is removed on clean unload; a stale file after a crash is evidence for the next boot.
3. **Boot sweep** — on startup `engine::reap_orphans` kills any live `llama-server` recorded in `run/engine.json` (verifying its argv mentions the group id before signalling), then scans `ps` for processes launched from *this* home's `llama-server` binary that are not owned by a live watchdog/daemon pair and terminates them. This also cleans up orphans left by old builds.
4. **Graceful paths + desktop shell** — `POST /api/shutdown` (authenticated) and `SIGTERM`/`SIGINT` run `engine.unload()` before exit. The Tauri shell passes `MEOWAI_PARENT_PID=<shell pid>`; the daemon polls it every 700 ms and shuts down cleanly when the app dies. On quit the shell sends `SIGTERM`, waits up to 5 s for `meowd` to exit (it unloads the model), then escalates and finally sweeps for any leftover `llama-server` tied to the home.

Verified: `kill -9 <meowd>` with Qwen4 loaded removed `llama-server` + watchdog within 1.6 s; killing the parent of `meowd` produced a clean engine.json-removed shutdown in <1 s; quitting the installed app with a model loaded left zero `llama-server`, `meowd` or app processes.

## Context Streaming Engine (disk-paged chat memory)

A 16 GB machine cannot hold a 1M-token KV cache, but it can hold a 1M-token *conversation*. MeowAI separates the two:

- **Durable store** — `context.rs` writes each chat to `MEOWAI_HOME/context/sessions/<id>.json` (atomic temp+rename, 0600, 2 GB / 1,000-session budget, path-validated ids) and exposes `/api/context/sessions`. The web store (`chatStore.ts`) syncs two-way on boot (`hydrateFromDaemon`), debounces writes (`flushSync`, 800 ms) and demotes localStorage to a cache for chats under ~3.5 MB.
- **Pager** — `contextPager.ts` runs per request: (1) enforce the logical memory limit (newest N tokens; default 1M); (2) if everything fits the active prompt budget (`active ctx − reply reserve − 512`), send it unchanged; (3) otherwise keep recent turns verbatim (~64% of budget), rank paged-out turns against the question + recent context (BM25-ish TF-IDF, exact-token boost, slight recency), recall the best passages up to ~30% of the budget (full turn if it is small, otherwise a window centered on the best-matching keyword), and fill leftover budget with a compact digest of the nearest paged turns. The system prompt gets the digest; the request never exceeds the window.
- **Observability** — every assistant message stores `pager` stats (`activeTokens`, `pagedMessages`, `retrievedMessages`, `logicalTokens`, `limit`, `limited`) shown as `ctx X tok · N paged · M recalled`; the composer footer shows the live `Context stream:` line.
- **Settings** — `contextStreaming` (default on), `memoryTokens` (default 1,048,576), context windows up to 1,048,576 tokens.

## Graph Memory Engine

The Context Streaming Engine (v0.8) keeps long chats working inside a hardware-sized window; the Graph Memory Engine (v0.9) makes the recall accurate.

1. **Graph construction (`apps/web/src/graphMemory.ts`).** For every message, lightweight entity extraction finds capitalized names/phrases, acronyms/identifiers (`APRICOT-42`, `ORION-7`), emails, URLs and "X's" possessives. Each turn gets `turn → entity` mentions; entities that co-occur in a turn are linked, and turn adjacency adds temporal edges. All weights are tiny integers, so a graph for 4,000 messages builds in ~110 ms in the browser.
2. **Persistence.** The serialized graph (`serializeGraph`, ~1–2 KB per 100 turns) is stored beside the transcript: `~/.meowai/context/graph/<id>.json` (atomic write, 0600, 2 GB total budget). `POST /api/context/graph/{id}` saves it; `DELETE /api/context/sessions/{id}` removes session + graph together; `GET /api/context/sessions/{id}` returns both (`session.graph`).
3. **Recall at request time.** When the chat exceeds the active window, `pageConversation()` (a) always keeps recent turns (64% of prompt budget), (b) runs a **2-hop traversal** from entities in the current question — question entity → linked entities → turns mentioning them — and pulls the best matching old turns (30% budget) with a `[Recalled via memory graph (path)]` marker, (c) falls back to BM25 lexical scoring for unlinked facts, and (d) adds a one-line archive digest of nearby paged turns. Unrelated questions never pull unrelated facts.
4. **Observability.** Per reply: `ctx 9,192 tok · 68 paged · 3 recalled · graph 10 ent · 2-hop`; composer footer: `Context stream: 49 msgs (9,192 tok active) · 68 paged to disk · 3 recalled via graph (10 ent · 275 links · 2-hop)`.
