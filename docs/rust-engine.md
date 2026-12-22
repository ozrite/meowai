# Native Rust inference engine (experimental)

Status: **local branch `feat/rust-engine` only — not merged to `main`, not released, not yet wired as the default `meowd` backend.**

This document records the P0 + P1 milestone of the plan: build a correctness-gated native Rust core for MeowAI, starting with the installed **Qwen3.5-4B hybrid** model, while keeping `llama.cpp` as the reference oracle and shipped fallback.

## What exists now

### `crates/meow-engine`

| Module | Contents |
|---|---|
| `gguf.rs` | GGUF v2/v3 reader: metadata (all scalar/array types), tensor table, validation, read-only `mmap` weight access (`libc::mmap`, page-aligned, cross-platform owned fallback) |
| `quant.rs` | `F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K` block dequantization and `dot_row`; fused **AArch64 NEON** kernels for `Q4_K` and `Q6_K` rows |
| `tokenizer.rs` | GPT-2 byte-level BPE with the `qwen35` pre-tokenization rules (contractions, letter/mark runs, single digits, punctuation with trailing newlines, whitespace handling) |
| `ops.rs` | RMSNorm, gated RMSNorm/L2 norm, SiLU, softplus, sigmoid, NEOX/IM-RoPE text rotation, quantized `matvec` with Rayon over rows, argmax, softmax |
| `model.rs` | Qwen3.5 hybrid forward pass: embedding, 32 trunk layers (24 gated-delta-net recurrent + 8 full attention), dense SwiGLU FFN, tied LM head, conv/GDN/KV state |
| `bin/meow-engine.rs` | CLI: `inspect`, `tokenize`, `generate` (with `--show-logits`), `probe` |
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
| Unit tests (`cargo test -p meow-engine`) | **12 passed** (`tokenizer`, `quant`, `ops`, `gguf`, `model` + 2 integration parity tests when the model is present) |
| Tokenizer round-trip vs `llama-tokenize` | exact IDs `[9419, 11, 1814, 0, 198, 760, 3841, 13477, 37550, 1892, 50203, 220, 16, 17, 18, 13]` and exact decode |
| Greedy parity vs `llama-completion` (temp 0, top-k 1, seed 42, `-no-cnv`) | **Exact** on `Hello` (12 tokens), `The capital of France is`, `def fib(n):`, `Write a haiku about rain:`; `Once upon a time` only differs on a near-tie (`land` logit 19.4623 vs `world` 19.4613, Δ0.001) |
| `Hello` greedy reference | `, here is a question about the 2024` → IDs `[11, 1532, 369, 264, 3296, 883, 279, 220, 17, 15, 17, 19]` |
| Throughput | ~6.3 tok/s decode on 4B Q4_K_M with NEON kernels (llama.cpp reference on this machine: ~10.9 tok/s); prefill 4 tokens in 674 ms |
| Hardware probe | 8 logical CPUs, 16 GiB RAM, F_NOCACHE disk read ~2.0 GiB/s cold (warm reads report higher) |

Run the parity tests:

```bash
cargo test -p meow-engine --test parity
```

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
- Speed is ~0.58× llama.cpp on the same 4B model (P1 correctness-first target was within ~0.8×). P2 optimizations: quantized activation (`Q8_K`) + `sdot`/`i8mm` kernels, batched prefill, expert cache for MoE families.
- P2 target remains the **Qwen4-35B-A3B MoE stream engine** with learned hot-expert cache, async pread, router-lookahead prefetch and union batching — using the same correctness gate.

Nothing in this directory is pushed to GitHub or merged to `main` yet.
