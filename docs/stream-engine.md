# MeowAI Stream Engine

MeowAI Stream is the engine strategy for running **sparse MoE models larger than
memory** (e.g. Qwen4-35B-A3B, Kimi K3, DeepSeek V4.1 Flash) as fast as the
machine physically allows.

It has two layers:

1. **Stream profile (this release).** An adaptive llama.cpp launch planner,
   built into `crates/meow-core/src/stream.rs`, that turns the installed
   `llama-server` into a guarded disk-streaming MoE engine.
2. **Kernel roadmap (next).** Parallel expert prefetch, LES lookahead expert
   scheduling and custom Metal kernels (see *Roadmap* below).

## When it is used

The supervisor picks the Stream profile automatically when **all** of these
hold, and falls back to the standard llama.cpp profile otherwise (or if the
streamed launch fails to become healthy):

- the model is sparse MoE (`is_moe` from GGUF metadata / name heuristic);
- the Fit Engine rates it `offload` — it does not fit usable memory but fits
  on disk (`disk_space_needed <= available_disk`);
- a GPU/Metal backend is present;
- the installed `llama-server --help` advertises every required flag
  (`--moe-cache-mib`, `--cpu-moe`, `--no-repack`, `--flash-attn`,
  `--load-mode`, `--lazy-mode`, `--cache-type-k`).

Disable with `MEOWAI_STREAM=off` (or `0/false/no`).

## What the Stream profile does

| Knob | Value (auto) | Why |
|---|---|---|
| `--moe-cache-mib` | `(RAM − reserve) / 3`, clamped 1–6 GiB (≈4.7 GiB on 16 GB) | Hot experts live in unified memory/Metal working set |
| `--cpu-moe` + `--no-repack` | on | Keep expert weights host-side so they can be cached/streamed; required for the MoE cache |
| `LLAMA_MOE_CACHE_DIRECT_IO=1` | on | Cold expert reads bypass the page cache (`F_NOCACHE`), so streaming never evicts hot weights or KV |
| `--moe-cache-cpu-share 0` | 0 | Cache misses run on GPU from the cache instead of thrashing CPU threads |
| `--lazy-mode on` + `--override-tensor per_layer_token_embd=CPU` | on for Qwen4/Engram models | Engram / per-layer embedding tables stay lazily mmap'd on SSD instead of occupying resident memory |
| `--cache-type-k/v` | `q4_0` on ≤24 GB machines, `q8_0` above | Quantized KV frees memory for more cached experts and longer context |
| `--gpu-layers 99 --fit off --flash-attn on` | on | All non-expert layers on Metal, explicit manual plan (no fit governor guesswork) |
| `--batch-size 1024 --ubatch-size 512` | on | Keeps compute buffers small under tight unified memory |
| `--moe-cache-prefetch` | added only if the runtime supports it | Uses upstream next-expert prefetch when available (llama.cpp PR #35007 in newer builds) |
| context | 8 192 tokens under 24 GB, 16 384 under 48 GB, 32 768 above; capped by model training context, KV budget (`usable / 6`) and any explicit request | Honest default for streamed MoE |

Tuning overrides (environment variables read at load time):

- `MEOWAI_STREAM=off` — never use the Stream profile.
- `MEOWAI_STREAM_MIB=6000` — expert cache size in MiB (clamped 512–16384).
- `MEOWAI_STREAM_CTX=16384` — stream profile context length (clamped to the model's training context and KV budget).

## Why this is faster than default llama.cpp for oversized MoE

Default llama.cpp tries to fit a model with `--fit`. When the experts exceed
memory, weights are simply mmap'd and the OS page cache is left to thrash:
every token can re-read gigabytes of expert matrices while evicting the KV
cache and GPU-shared pages. The Stream profile instead:

- pins the shared layers and KV in memory and quantizes KV;
- keeps a bounded hot-expert cache in unified memory sized from live free RAM;
- streams cold experts and Engram tables with direct I/O that bypasses the page
  cache — repeat reads of hot experts stay cached, misses do not pollute it;
- removes the fit governor's conservative mmap fallback (`--fit off`) so the
  plan is deterministic and logged.

On 16 GB Apple Silicon, upstream measurements of this llama.cpp mechanism
(16 GB M4 mini, Qwen4-35B-A3B UD-Q4_K_M ~35 GB) show ~6 tok/s decode with the
prefetch PR — versus sub-1 tok/s page-cache thrashing — with the whole model
streaming from SSD. A 22.4 GB IQ2_XXS model leaves far more of the hot set in
memory, so MeowAI Stream targets that class of model directly.

The loaded model reports `mode`, `modeLabel`, `streaming` and `cacheMib` in
`/api/models`, the Chat selector ("Stream live · MeowAI Stream · 4.7 GB expert
cache") and the Model Hub card ("Live · Stream"), and every launch attempt is
logged to `logs/llama-server.log`.

## Fallback

Each load attempt is logged and health-checked. If the Stream attempt exits
early, times out, or the runtime lacks a flag, the supervisor kills it, records
the reason in `llama-server.log`, and immediately launches the standard
llama.cpp profile (`--fit on`, auto GPU layers). A failed stream attempt never
leaves the model unavailable.

## Roadmap — beyond the llama.cpp launch profile

These are the kernel-level improvements that need a compiled fork of
llama.cpp; they are not in this release because the build host has no C/C++
toolchain, Metal compiler (`xcrun metal`), CMake or Ninja installed. The Rust
planner already probes for upstream flags so they activate as runtimes adopt
them.

1. **Next-expert prefetch pipeline** — overlap SSD reads of lookahead experts
   with current-layer compute (upstream PR #35007 `--moe-cache-prefetch`; the
   planner enables it automatically when a runtime advertises it).
2. **LES lookahead expert scheduling** — predict routed experts a few layers
   ahead (the technique behind MoEShift-class 20–36 tok/s on 24 GB M4/M5 Pros
   with 35 GB models) and prefetch them into the unified-memory cache.
3. **Custom Metal MoE kernels** — fused cache-lookup + dequant + matvec with
   resident/missing overlap instead of generic ggml mul_mat dispatch, plus
   pinned host<->GPU expert streaming.
4. **Learned hot-expert cache** — per-model routing statistics to keep the
   most frequently used experts resident across sessions (persisted in
   `cache/`).
5. **Fork build pipeline** — once a toolchain is present, a
   `scripts/build-runtime.sh` will build the patched llama.cpp per platform
   and `meowai runtime install` will prefer it when present.
