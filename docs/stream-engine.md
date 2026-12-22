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
| context | **32 768 tokens under 24 GB**, **65 536 on 24–48 GB**, **131 072 above 48 GB** (v0.7.0+); capped by the model training context, KV budget (`usable / 6`) and any explicit request (`POST /api/models/load {contextSize}` — e.g. 65 536 clamps to ≈50 972 on 16 GB) | Big enough for real prompts on 16 GB machines |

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

## Speculative decoding — draft heads & n-gram

Decode speed on Stream models is limited by how fast experts can be fetched
per token. MeowAI therefore proposes several tokens per step with a cheap
draft and lets the target model verify them in one pass — **lossless**, the
output distribution is unchanged because every token is checked by the main
model.

- **Draft heads (Stream Engine).** Qwen4-family repos publish small MTP
  (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, ~2.0 GB) and DFlash
  (`dflash2/…-Dflash2-Q8_0.gguf`, ~0.4 GB) draft heads. `GET /api/hub/model`
  lists them as `draftHeads`, ranked MTP first, then DFlash, then by quant
  quality. Model Hub can fetch the best head (`Add speed boost`, or the
  "Also download speed-boost draft head" checkbox when downloading a model).
  Drafts are ordinary ledger artifacts with `kind = "draft"` in the model's
  group, so they are resumable, verified by SHA-256, shown in Files and
  removed together with the model.
  Launch flags: `--spec-type draft-mtp --spec-draft-model <abs path>
  --spec-draft-n-max 4` (DFlash fallback: `draft-dflash`, `n-max 2`). The
  draft must stay on the GPU (`--spec-draft-ngl 0` collapses throughput).
- **n-gram speculation (resident models).** Standard GPU loads pass
  `--spec-type ngram-simple,ngram-cache` — no extra files, free speed-up on
  repeated or copy-heavy output, neutral on prose. Disable with
  `MEOWAI_SPEC_NGRAM=off`.

Sandbox sweep (llama.cpp b13515, Qwen4-35B-A3B IQ2_XXS + Stream args, decode
tok/s prose / code / copy; base avg 8.6 / 8.9 / 9.5):

| Speculation | prose | code | copy | notes |
| --- | --- | --- | --- | --- |
| `draft-mtp` n=4 | 10.6 / 11.8 / 10.5 (avg 11.0) | 11.1 / 13.6 / 9.2 (avg 11.3) | 18.2 / 13.1 / 16.7 (avg 16.0) | **chosen** — +27% avg, +69% copy |
| `draft-mtp` n=3 | 9.5 avg | 9.9 avg | 13.2 avg | +10% / +39% copy |
| `draft-dflash` n=2 | 12.3 / 7.7 | 11.0 / 7.5 | 12.4 / 8.8 | inconsistent — fallback only |
| `draft-mtp` n=3, draft on CPU (`ngl 0`) | 3.6 | 2.7 | 4.2 | never do this |
| `ngram-simple,ngram-cache` | 7.8 | 6.9 | 11.6 | hurts Stream — resident models only |

Resident 4B (`Qwen3.5-4B Q4_K_M`, fits fully): n-gram combo gave prose 17.3
(= baseline), code 20.0 (+1%), copy 53.8 (+175%). The active boost is shown
in Chat (`loaded.spec`: `mtp n=4`, `dflash n=2`, or `ngram`).

## Vision projector (`--mmproj`)

A multimodal projector (an `mmproj` GGUF) rides alongside the language model: the daemon downloads it into the model's group as a ledger-tracked `projector` artifact, and `engine.rs` appends `--mmproj <abs path>` **on the first launch attempt only**. If llama.cpp refuses the projector/model pairing, the retry omits it so text chat still loads. `LoadedInfo.vision` reports `vision (<file>.gguf)` and Chat shows `vision (…)` under the model selector. Projector files are ranked by quant (Q8_0 → Q6_K → Q5_K_M → Q4_K_M → BF16/F16 → F32). Verified with Qwen3.5 4B + `mmproj-Q8_0`: a 16×16 blue square + "What color is the square?" answered `Blue` at temp 0.

## Native Rust engine (opt-in, experimental)

`MEOWAI_ENGINE=rust` switches `meowd` from `llama-server` to the native Rust
`meow-engine serve` binary (see [docs/rust-engine.md](rust-engine.md)). It
implements the Qwen3.5-4B hybrid dense model and a Qwen4-35B-A3B (`qwen4exp`)
MoE streaming path with a 1–4 GiB LRU expert cache (`MEOWAI_EXPERT_CACHE_MIB`),
`pread` expert reads bypassing the page cache, parallel miss loading and union
batching of active expert matvecs. On the M3 16 GB Qwen4 IQ2_XXS benchmark it
reaches **5.3–6.4 tok/s decode / 4.1–6.0 tok/s prefill** with coherent output,
versus llama.cpp Stream+MTP's 15.3–18.3 tok/s decode (no MTP, Metal MoE kernels
or batched prefill in Rust yet). The 4B dense model is faster than llama.cpp
Metal on this machine (15.1 vs 10.9 tok/s). The default remains llama.cpp.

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

## Graph Memory Engine (v0.9)

Conversation memory beyond the model window is recalled through a client-side temporal knowledge graph (`apps/web/src/graphMemory.ts`) persisted at `~/.meowai/context/graph/<id>.json`. The pager keeps recent turns verbatim and adds 2-hop graph recall from the question's entities plus BM25 fallback, so multi-hop facts split across old messages are answered correctly without embeddings, extra RAM, or server round-trips. Measured on a 16 GB M3 with Qwen3.5 4B at an 8,192-token window: a 116-message / 101 KB chat answered "APRICOT-42" with stats `ctx 9,192 tok · 68 paged · 3 recalled · graph 10 ent · 2-hop` (22.8 tok/s); 4,000-message graph build 110 ms, query 10.5 ms.
