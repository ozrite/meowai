# Native Rust inference engine (experimental)

Status: **local branch `feat/rust-engine-p2` only — not merged to `main`, not released, and not the default `meowd` backend (opt-in via `MEOWAI_ENGINE=rust`).**

This document records the P0 + P1 + P2 milestones: a correctness-gated native Rust core for MeowAI — the **Qwen3.5-4B hybrid** dense engine and the **Qwen4-35B-A3B (`qwen4exp`) MoE streaming engine** — with `llama.cpp` kept as the reference oracle and shipped fallback.

## What exists now

### `crates/meow-engine`

| Module | Contents |
|---|---|
| `gguf.rs` | GGUF v2/v3 reader: metadata (all scalar/array types), tensor table, validation, read-only `mmap` weight access (`libc::mmap`, page-aligned, cross-platform owned fallback) |
| `quant.rs` | `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q6_K`, `IQ2_XXS`, `IQ4_NL` block dequantization and `dot_row`; **Q8A** activation quantization (int8 in 32-value groups: `d[8]`, `qs[256]`, `bsums[8]`) and fused **AArch64 NEON `vdotq_s32`** `Q4_K/Q6_K/IQ2_XXS/Q2_K × Q8A` row-dot kernels (precomputed signed IQ2_XXS grid table). Float/kernel fallback via `MEOWAI_ENGINE_NO_Q8K=1` |
| `tokenizer.rs` | GPT-2 byte-level BPE with the `qwen35` pre-tokenization rules (contractions, letter/mark runs, single digits, punctuation with trailing newlines, whitespace handling) |
| `ops.rs` | RMSNorm, gated RMSNorm/L2 norm, SiLU, softplus, sigmoid, NEOX/IM-RoPE text rotation, quantized `matvec` and union `matvec_multi` (shared Rayon pool over multiple expert matrices) over rows, argmax, softmax |
| `model.rs` | Qwen3.5 hybrid forward pass: embedding, 32 trunk layers (24 gated-delta-net recurrent + 8 full attention), dense SwiGLU FFN, tied LM head, conv/GDN/KV state |
| `qwen4.rs` | Qwen4-35B-A3B (`qwen4exp`) streaming MoE forward: 40 layers (32 merged-QKV/z gated-delta-net + 8 dense GQA with QSA block indexer), hyper-connection residual streams (`hc=4`) + low-rank mixers, PLE n-gram hash table at layer 1, 256-expert top-8 MoE + sigmoid-gated shared expert, LRU expert cache with `pread` direct I/O bypassing mmap and parallel miss loading |
| `serve.rs` | Embedded HTTP/1.1 server: `/health`, `/props`, `/v1/models`, `/v1/chat/completions` (SSE streaming + non-streaming), Qwen4/Qwen3.5 chat templates, reasoning/content split, stop strings, greedy + basic sampling, shared inference lock |
| `bin/meow-engine.rs` | CLI: `inspect`, `tokenize`, `generate` (with `--show-logits`), `serve`, `probe` |
| `tests/parity.rs` | Correctness gate versus `llama.cpp` (skips cleanly if the model is absent) |

### `crates/meow-tools`

- `make-icons` binary: Rust port of `scripts/make-icons.py` using the pure-Rust `png` crate. Draws the 1024² gradient cat mark, area-downsamples to every icon size, writes `icon.ico` (7 PNG frames), web `logo.png`, and builds `icon.icns` through `iconutil` on macOS. Generated all assets in **0.12 s** (no Pillow/Python).

## Qwen3.5-4B model details implemented

- 32 trunk layers (`blk.0..31`); `blk.32` nextn/MTP block is intentionally skipped in P1.
- Recurrent layers use Qwen gated-delta-net: `attn_norm` → `attn_qkv` (8192) + `attn_gate` (4096), depthwise causal conv (`k=4`, SiLU), L2-normalized Q/K per 128-dim head, decay `exp(softplus(alpha + dt_bias) * ssm_a)`, per-v-head delta state `[128×128]`, gated RMSNorm, `ssm_out` → 2560.
- Every 4th layer (3, 7, 11, …, 31) uses full attention: interleaved q+gate projection (16 heads × 256 q + 256 gate), GQA with 4 KV heads, per-head RMSNorm, IM-RoPE (64 dims, base 1e7), sigmoid output gate, `attn_output` → 2560.
- FFN: SwiGLU gate/up (2560→9216) → down (9216→2560), with post-attention RMSNorm.
- Output: final RMSNorm + tied `token_embd` Q6_K LM head (248,320 vocab).

## Verification

Run on Apple M3 16 GB, macOS 26.6, 4B Q4_K_M (2.78 GB):

| Check | Result |
|---|---|
| Unit tests (`cargo test -p meow-engine --lib`) | **11 passed** (`tokenizer`, `quant`, `ops`, `gguf`, `model`) |
| Integration parity tests (`--test parity`) | **3 passed**: tokenizer, greedy fixture, Q8A-vs-f32 dot agreement on real weights (mean error < 2%, max abs < 0.05 over sampled rows) |
| Tokenizer round-trip vs `llama-tokenize` | exact IDs `[9419, 11, 1814, 0, 198, 760, 3841, 13477, 37550, 1892, 50203, 220, 16, 17, 18, 13]` and exact decode |
| Greedy parity vs `llama-completion` (temp 0, top-k 1, seed 42, `-no-cnv`, Metal reference) | **5/5 prompts exact for 20 tokens** with the Q8A dot-product path: `Hello`, `The capital of France is`, `def fib(n):`, `Write a haiku about rain:`, `Once upon a time` (matches also on the previously near-tied `land/world` output) |
| `Hello` greedy fixture | `, here is a question about the 2024-2025 school year.` (first 12 IDs `[11, 1532, 369, 264, 3296, 883, 279, 220, 17, 15, 17, 19]` match the parity test) |
| Decode throughput (4B Q4_K_M, M3 16 GB) | Q8A + NEON `vdotq_s32`: **14.4 tok/s** (12 tokens), **15.4 tok/s** (32 tokens), **13.5–13.9 tok/s** across 3×64-token greedy runs; float fallback (`MEOWAI_ENGINE_NO_Q8K=1`) 7.37 tok/s; `llama.cpp` Metal reference on this machine: **10.9 tok/s** → Rust path is **~1.25–1.4× faster on decode** |
| Hardware probe | 8 logical CPUs, 16 GiB RAM, F_NOCACHE disk read ~2.0 GiB/s cold (warm reads report higher) |

Run the parity tests:

```bash
cargo test -p meow-engine --test parity
```

Profile the hot tensors (env toggle): `MEOWAI_ENGINE_PROFILE=1 cargo run --release -p meow-engine -- generate <model.gguf> --prompt "Hello" --max-tokens 32` prints per-tensor matvec timings to stderr.

CLI examples:

```bash
cargo run --release -p meow-engine -- inspect  <model.gguf>
cargo run --release -p meow-engine -- tokenize <model.gguf> --text "Hello"
cargo run --release -p meow-engine -- generate <model.gguf> --prompt "Hello" --max-tokens 12 --show-logits 5
cargo run --release -p meow-engine -- probe    <model.gguf>
cargo run --release -p meow-tools --bin make-icons -- .
```

## Honest limits / next milestones

- **Not wired into `meowd` yet.** The daemon still uses `llama-server`; this branch proves the Rust core's correctness and gives us the base for the streaming engine.
- No chat template / OpenAI SSE server / tools / vision in the Rust CLI yet.
- Decode speed is now **~1.25–1.4× llama.cpp Metal** on this 4B model using Q8A (int8 per-32 activations) + NEON `vdotq_s32`; the float fallback is slower (`7.37 tok/s`) but available via `MEOWAI_ENGINE_NO_Q8K=1`. Q8A is lossy activation quantization — it is gated by the parity fixtures and should be re-validated per model before enabling by default. Prefill is still token-by-token (no batched prefill yet). P2 still adds batched prefill, MoE streaming/expert cache for large models, and daemon integration.
- P2 target remains the **Qwen4-35B-A3B MoE stream engine** with learned hot-expert cache, async pread, router-lookahead prefetch and union batching — using the same correctness gate.

Nothing in this directory is pushed to GitHub or merged to `main` yet.

## P2 — Qwen4-35B-A3B MoE streaming engine + opt-in daemon wiring

### Qwen4 (`qwen4exp`) model implemented

Model used for verification: `Qwen4-35B-A3B-UNCENSORED-GGUF/Qwen4-35B-A3B-IQ2_XXS.gguf` (22.4 GB, 882 tensors, 40 layers, 256 experts top-8, vocab 248,320; mixed IQ2_XXS/Q2_K/Q4_K/BF16/Q6_K/IQ4_NL weights, 11.5 GB PLE table accessed lazily from the mmap).

- **Hyper-connections**: four residual streams (`hc=4`, flat stream-major `[4, 2048]`), RMS-norm + low-rank (`256`) per-stream mix/gates, per-stream output injection `2*sigmoid(inject/4)`; final output HC mixer + tied Q6_K LM head with no final norm.
- **32 gated-delta-net layers**: merged `attn_qkv_gate` (Q/K/V + gate z), `ssm_beta_alpha` BF16, depthwise conv `k=4`, per-head L2-normed Q/K, delta state `[32×128×128]`, sigmoid-gated RMSNorm (Qwen4 differs from Qwen3.5's SiLU gate), output scale `1/sqrt(128)`.
- **8 full-attention layers** (3, 7, …, 39): 16 query heads × (256 q + 256 gate) interleaved per head, GQA 2 KV heads, per-head RMSNorm, IM-RoPE (64 dims), sigmoid output gate; **QSA lightning indexer** with 4×128 heads, k-pooling=4, top-2048 cell budget over pooled blocks (all cells while ≤2,048 tokens) and dense attention over the selected cells.
- **PLE (per-layer embedding)**: 16 hash heads × 128 dims from `per_layer_token_embd.weight` (16 × ~10M rows) using the Qwen4 n-gram hash (`n=2,3`, EOS sentinel 248044, layer multipliers); key/value projections, grouped RMSNorm, causal conv (`k=4`, dilation 3), gap-less residual update with gated skip.
- **MoE**: `ffn_gate_inp` router → softmax → top-8, weights renormalized over selected probabilities (sum clamp `6.1035e-5`); SwiGLU experts (2048→512→2048) + shared SwiGLU expert gated by `sigmoid(dot(ffn_gate_inp_shexp, x))`.

### Expert streaming cache

- `WeightData::read_range` uses `pread` on the model file for expert weights, bypassing the mmap page cache (so hot cache and OS page cache cannot double-count memory).
- Per-layer LRU `ExpertCache` with byte budget `MEOWAI_EXPERT_CACHE_MIB` (CLI default **4096 MiB**; daemon default `(RAM − reserve)/4`, clamped 1024–4096 MiB). Expert matrices are loaded on miss via parallel `pread` (Rayon), keyed by layer + expert, with hit/miss/byte counters (`Q4_CACHE_STATS=1`).
- **Union batching**: `ops::matvec_multi(RawSpec...)` quantizes activations once and computes all active experts' gate+up projections in one row-parallel Rayon pool (then all down projections in one pool), instead of 24 separate matvec fan-outs per layer.
- `MEOWAI_QWEN4_TIME=1` (serve without `--quiet`, or CLI) prints per-category timing (`ple`, `hc_mix`, `recurrent`, `full_attn`, `moe`, `output`, `forward`, `embed`) and expert cache hit/miss stats.

### Opt-in daemon wiring (`MEOWAI_ENGINE=rust`)

- Set `MEOWAI_ENGINE=rust` (also accepts `meow-engine|native|1|on|true|yes`) to launch the Rust engine instead of `llama-server`; `MEOWAI_ENGINE_BIN` overrides binary lookup (sibling of `meowd`, ancestor `target/{release,debug}`, `~/.meowai/bin`, `PATH`).
- `crates/meow-core/src/engine.rs` builds a `LaunchSpec` for `meow-engine serve <model> --host 127.0.0.1 --port <free> --context <ctx> --quiet`, reports Stream mode + `MeowAI Stream` label + cache MiB for MoE models, and skips llama-only flags (cache-reuse, KV quant, projector, draft speculation). If the Rust binary is missing while `MEOWAI_ENGINE=rust`, the load fails with an actionable error rather than silently falling back.
- End-to-end verified through `meowd` on a temp home copy (daemon port 18887): `/api/models/load` spawned `target/release/meow-engine serve`, reported `mode=stream`, `modeLabel="MeowAI Stream"`, `cacheMib=2048`, `streaming=true`; `/v1/chat/completions` returned `Greetings.` for "Say hello in one word." (29 prompt tokens @3.10 tok/s, 2 decode tokens @5.11 tok/s); unload left no `meow-engine` process.
- Chat templates implemented for Qwen4 and Qwen3.5 (system line with reasoning effort, tools block, user/assistant/system/tool roles, `<think>` generation prompt, `enable_thinking=false` → effort off). Special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`) are encoded as single tokens via `Tokenizer::encode_with_special`; UTF-8 bytes carry cleanly across SSE tokens.
- Serve API: `GET /health`, `GET /props`, `GET /v1/models`, `POST /v1/chat/completions` (OpenAI-compatible `stream: true|false`; SSE deltas separate `reasoning_content` from `content` on `</think>`; stop strings; temperature ≤ 0 greedy or top-k/top-p/seed sampling; `timings` with prompt/decode tok/s). Inference is serialized with a mutex.

### Qwen4 verification (M3 16 GB, IQ2_XXS, ctx ≤ 512 for parity)

| Check | Result |
|---|---|
| Tokenizer | `Hello` → `[9419]`; `The capital of France is` → `[760, 6511, 314, 9338, 369]` — exact vs `llama-tokenize` |
| Reference logits (llama.cpp, prompt `Hello`) | float path (`MEOWAI_ENGINE_NO_Q8K=1`) correlation **0.9979**, cosine **0.9988**; top-5 matches reference set `[11, 4858, 3709, 0, 660]` (reference top: 11, 4858, 3709, 0) |
| Layer parity (layer 0) | raw delta attn rms 0.001030 (ref 0.001030), gated norm rms 0.2407 (ref 0.2407), linear attn out rms 0.5423 (ref 0.5423), top-8 expert IDs and normalized weights match |
| Greedy text | **Not token-exact under Q8A vs llama Q8_K**: prompt `Hello` 8 tokens gives `, I'm trying to create a simple` (rewarding coherent continuation) vs llama reference `, I'm new to this`; divergence begins at token ~4. Float path is closer but still subject to per-layer quantization noise. Qwen3.5-4B parity gate (`5/5` prompts exact) remains green. |
| Output quality | Serve request "Write one sentence about the sea." (thinking off) produced coherent prose: *"The sea stretches beyond the horizon like a forgotten promise..."* |
| Unit + parity tests | `cargo test -p meow-engine`: **11 unit + 3 integration parity tests pass** |

### Benchmarks (same M3 16 GB, Qwen4-35B-A3B IQ2_XXS, temp 0, max_tokens 64, thinking off, greedy)

Rust `meow-engine serve` (expert cache 4096 MiB, ctx 2048) vs `meowd` default llama.cpp Stream Engine + MTP draft head (`--spec-type draft-mtp --spec-draft-n-max 4`, cache 4778 MiB):

| Task | Rust prompt tok/s | Rust decode tok/s | llama Stream+MTP prompt tok/s | llama Stream+MTP decode tok/s |
|---|---:|---:|---:|---:|
| Prose | 4.13 (34 tok) | **6.07** (64 tok) | 14.34 (33 tok) | **15.31** (64 tok) |
| Code | 5.10 (34 tok) | **5.33** (64 tok) | 25.24 (33 tok) | **18.31** (64 tok) |
| Copy | 5.98 (44 tok) | **6.39** (10 tok, EOS) | 31.20 (43 tok) | **9.56** (57 tok) |

- Rust Qwen4 steady-state decode is **5.3–6.4 tok/s**, coherent, and within ~1.5× of llama.cpp Stream **without** MTP speculation on decode (llama baseline prose avg in `docs/stream-engine.md`: 8.6 tok/s; earlier warm single-prompt smoke: 5.09–6.39 tok/s). llama's MTP head + Metal offload is **~2.5–3.4× faster decode** and **3–6× faster prefill**; Rust MoE has no MTP, no Metal kernels, and no batched prefill yet.
- Per-category time on a 62-forward run (prompt+decode, 15.9 s total): `moe` 7.40 s (46.5%), `recurrent` 3.42 s (21.5%), `hc_mix` 2.67 s (16.8%), `output` 1.13 s (7.1%), `full_attn` 0.84 s (5.3%), `ple` 0.45 s (2.8%). `moe` is dominated by expert matvec compute/misses; overlapping disk reads and learned persistent hot-expert placement remain future work.
- Pure P1 regression check after P2 changes: Qwen3.5-4B Q4_K_M dense decode on `meow-engine generate` = **15.14 tok/s** (32 tokens), unchanged vs P1 (14.4–15.4 tok/s) and ~1.4× llama.cpp Metal (~10.9 tok/s).

### Honest P2 limits

- **Not default**: opt-in only (`MEOWAI_ENGINE=rust`); `main` and releases still default to `llama-server`.
- Qwen4 engine supports the installed `qwen4exp` single-model configuration only (40 layers, hc=4, PLE layer 1, 256/8 experts, QSA kpool=4, 24 recurrent/8 full attention); no MoE model beyond this file class, no MTP/draft head, no vision, no tools execution (templates carry tool definitions only), no KV cache reuse between requests (new state per request), no continuous batching.
- Expert cache is **LRU only** — learned hot-expert stats persisted across sessions, router-lookahead prefetch, and true async overlap of expert I/O with compute are not implemented yet (parallel `pread` per layer is implemented; `matvec_multi` union batching is implemented).
- Q8A activation quantization is lossy and not greedy-exact on Qwen4-35B (see verification table); this is acceptable for the opt-in streaming path but should be re-validated before any default switch. Prefill remains token-by-token for both models (MoE prefill 4–6 tok/s vs llama 14–31 tok/s).
