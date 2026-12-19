# Roadmap

MeowAI 0.1 is a working local inference workbench: Hugging Face GGUF model
manager with a resumable, checksum-verified, reconcilable ledger; a Fit Engine
that gives honest per-machine estimates; scoped API keys; an OpenAI-compatible
gateway with streaming; and a themed desktop-grade UI.

The items below are the path from "honest and fast for models that fit" to
"best possible local engine for frontier sparse MoE models on small machines".

## Now (0.1.x)

- Finish the Tauri desktop shell packaging (dmg/AppImage/msi) and first-run
  onboarding in the UI.
- Model update flow: detect new revisions of an installed repo and offer a
  quant swap with ledger bookkeeping.
- Context-size control in the UI when loading a model.
- Better uncensored/abliterated discovery: curated collections, license and
  gating badges, and a safe-for-work filter.
- Windows and Linux CI smoke tests of the runtime bootstrap script.

## Next: fit quality

- **Precise KV-cache accounting from GGUF metadata** for every architecture
  (GQA, SWA, MLA), including KV quantization (`--cache-type-k/v q8_0`) as an
  explicit trade-off control.
- **Continuous hardware refresh** during downloads so the fit badge reflects
  current free RAM, not just the launch snapshot.
- **Benchmark memory mode**: after first load, record actual context, RSS, and
  tok/s per (device, model) and use those measurements instead of estimates.
- **Per-model load profiles** (context, batch/ubatch, MoE offload, threads)
  editable in the UI and stored in the ledger.

## Next: speed on real hardware

- **mlx-lm backend on Apple Silicon**, auto-selected for architectures it
  supports, with the same engine interface and OpenAI gateway. This is the
  single biggest speed win on M-series Macs.
- **llama.cpp flags surfaced safely**: `--cache-reuse`, KV cache types,
  prompt-cache persistence across unload/load, `--no-mmap` when it helps.
- **Speculative decoding** using small draft models or n-gram lookups, with an
  automatic "is this worth it for this model/hardware" check.

## Later: frontier MoE on 8–16 GB

The hard problem is real: a 552B or 2.8T sparse MoE cannot fit in 16 GB. These
are research tracks with clear success metrics (tokens/sec at acceptable
quality per GB of memory):

1. **Tiered execution beyond mmap.** Layer-aware expert prefetching and an
   LRU "hot expert" cache in RAM/VRAM (llama.cpp has early `--moe-cache-*`
   building blocks). Target: >1 tok/s for mid-size MoE from SSD, not just
   "loads".
2. **Speculative expert routing.** Draft the expert selection with a tiny
   router model so only the experts actually needed are read from disk.
3. **Cold/warm segment quantization.** Keep attention and hot experts at
   higher precision, stream cold experts at low precision.
4. **Unified memory-aware scheduling on macOS.** Coordinate GPU wired memory
   and CPU mmap page cache instead of competing for the same pool.
5. **Streaming GGUF cache across restarts.** Remember byte-range access
   statistics per model so the second run warms the right pages first.

Each track ships only when it is measurably better and never at the cost of
silent OOMs or unaccounted files.

## Product

- Agent mode with MCP tools and skills wired through the Extensions registry.
- Import chats from OpenAI/Anthropic/Ollama formats; shareable prompts.
- Local OpenAI-compatible embeddings/rerankers and vision (mmproj) helpers in
  the model picker.
- Optional LAN sharing with TLS, paired-device keys, and per-key rate limits.

## Non-goals

- Closed-source components or telemetry by default.
- Hiding hardware limits behind optimistic badges.
- Writing outside `MEOWAI_HOME`.
