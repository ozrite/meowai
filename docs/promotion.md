# Promoting MeowAI — launch & distribution research

A practical, honest playbook for getting MeowAI in front of people who run local models,
download it, star it, donate, and contribute. Everything here points at the public repo
(`https://github.com/ozrite/meowai`) and the landing page (`https://ozrite.github.io/meowai/`).

## Positioning (the one-line pitch)

> **MeowAI runs 22 GB frontier MoE models on a 16 GB laptop — at usable speed — inside one
> accountable folder, with machine-aware model search and an OpenAI-compatible API. MIT, open source.**

What makes it different from LM Studio / Unsloth Studio / Jan / Ollama:

1. **Stream Engine** — hot-expert cache on GPU + direct-IO SSD streaming + lazy Engram tables +
   lossless speculative decoding (MTP / DFlash draft heads, n-gram boost). Real numbers in
   [`docs/stream-engine.md`](stream-engine.md).
2. **Fit Engine + machine-aware Hub search** — every Hugging Face result is scored against the
   machine the daemon is running on and recommended quants are highlighted automatically.
3. **One accountable root** (`~/.meowai`) — every model, shard, partial download, draft head,
   runtime, log and DB row is tracked in a SQLite ledger; `doctor` / `repair` keep it consistent.
4. **Local agent tools + MCP** — web search/fetch, headless Chrome, home-scoped files, opt-in
   shell, stdio MCP servers, built-in tool loop.
5. **Desktop + web UI + OpenAI-compatible API** with scoped, Argon2id-hashed keys.

## Launch assets (already live)

| Asset | URL |
| --- | --- |
| GitHub repo | https://github.com/ozrite/meowai |
| Landing page | https://ozrite.github.io/meowai/ |
| Latest release (DMG, app zip, SHA256SUMS) | https://github.com/ozrite/meowai/releases/latest |
| Stable DMG link | https://github.com/ozrite/meowai/releases/latest/download/MeowAI_aarch64.dmg |
| Docs | `docs/architecture.md`, `docs/stream-engine.md`, `docs/agent-tools.md`, `docs/api.md`, `docs/extending.md`, `docs/roadmap.md` |

Before each launch post: replace the hero screenshot in `site/assets/` if the UI changed,
run `bash scripts/deploy-pages.sh`, and double-check the download link returns a DMG.

## Where to post (ranked by fit × effort)

### 1. High-signal communities (do these first)

- **r/LocalLLaMA** (Reddit) — the single best audience for a local-inference engine. Post the
  benchmark story with real numbers, screenshots, and the repo link. Flair: *Discussion* or *New Base Model* is wrong; use *Tutorial | Guide* / *Resources*.
- **Hacker News — Show HN** — title format: `Show HN: MeowAI – run 22 GB MoE models on a 16 GB Mac with speculative decoding`.
  Post Tue–Thu morning US time; answer every comment for the first 4 hours.
- **Unsloth Discord / r/unsloth** — the chat UI is Unsloth-style and the Stream Engine pairs with
  Unsloth's Qwen4 GGUFs + MTP draft heads; frame as "built on top of unsloth GGUFs".
- **llama.cpp GitHub Discussions** — *Show and tell* thread + the *Performance of llama.cpp on
  Apple Silicon* discussion with your M3 numbers and flags (be transparent that MeowAI is a
  launcher/orchestrator on top of llama.cpp, not a fork).
- **Hugging Face community** — post a short write-up on the model pages you support
  (`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`, `AtomicChat/...`) or a HF Space/community blog.
- **LocalLLaMA / Ollama / LM Studio / Jan Discords** — share in #showcase / #projects channels;
  read each server's self-promotion rules first.
- **r/selfhosted, r/opensource, r/rust, r/tauri** — angle: one accountable folder, MIT, Rust daemon + Tauri app.

### 2. Launch platforms

- **Product Hunt** — schedule a Tuesday/Wednesday launch; tagline: *"Run 35B MoE models on a 16 GB laptop."*
- **Show HN** (above), **Lobsters** (tag `ai`, `rust`), **Tildes** (~comp).
- **OpenAlternative / AlternativeTo / LibHunt / Awesome Selfhosted** — list as an open-source
  alternative to LM Studio / Jan / Ollama. Check each directory's submission rules.
- **Awesome lists** (PRs welcome): `awesome-local-llms`, `awesome-llama-cpp`, `awesome-selfhosted`,
  `awesome-rust`, `awesome-tauri`, `awesome-gguf`. Keep the entry to one accurate line.

### 3. Blogs & articles (write once, cross-post with canonical URLs)

- **dev.to** (existing account `ozrite`) — best low-friction first post.
- **Medium / Hashnode / Substack / personal blog** — republish with `canonical_url` pointing at dev.to or GitHub.
- **Hugging Face blog / community articles**, **GitHub Discussions** (repo's own Announcements category).

Suggested article ideas (each with reproducible commands from this repo):

1. *"How I ran a 22.4 GB 35B MoE model on a 16 GB M3 at ~11 tok/s"* — Stream Engine + MTP draft
   head sweep table (`docs/stream-engine.md`), including the negative results (dflash, n-gram on Stream).
2. *"Machine-aware model search: scoring every Hugging Face GGUF against the hardware underneath"* —
   Fit Engine heuristics + screenshots of recommended-first search.
3. *"One folder, zero dangling files: a ledger for local models"* — artifact state machine,
   `doctor` / `repair`, partial downloads, draft heads.
4. *"MeowAI vs LM Studio vs Unsloth Studio: what each is good at"* — fair comparison; link their
   docs, explain where MeowAI differs (Stream Engine, ledger, machine-aware search).

### 4. Newsletters (short pitch + repo link)

- TLDR AI, Ben's Bites, The Neuron, AI Tool Report, The Rundown AI, Import AI, Last Week in AI.
- Most have a "submit a tool" form or tips@ email; lead with the 16 GB / 22 GB model hook and
  the MIT license.

### 5. Social & video

- **X / Twitter, LinkedIn, Bluesky, Mastodon (fosstodon.org)** — 60-second screen recording:
  search → recommended quant → download → chat with Qwen4-35B-A3B on a 16 GB Mac.
- **YouTube / Shorts / TikTok** — "22 GB model on a 16 GB laptop" demo; link the release in the description.
- **GitHub README badges + Topics** — set topics: `local-llm`, `llama-cpp`, `gguf`, `moe`,
  `inference-engine`, `speculative-decoding`, `tauri`, `rust`, `apple-silicon`, `openai-api`.
- Enable **GitHub Discussions** and pin a "Show your setup / benchmarks" thread.

## Post templates

**Show HN / Reddit title:**
> Show HN: MeowAI – 22 GB MoE models on a 16 GB laptop (MIT, one-folder, OpenAI-compatible)

**Short body:**
> I built MeowAI, an MIT local inference studio. On a 16 GB M3 it loads Qwen4-35B-A3B
> (22.4 GB, IQ2_XXS) with a Stream Engine (hot-expert cache + direct-IO SSD streaming + lazy
> Engram) and speculative decoding from the model's MTP draft head: +27% average decode in a
> three-task sweep (+69% on copy-heavy output), ~14 tok/s in a live short reply. It also scores
> every Hugging Face GGUF search result against the machine it runs on and highlights the quant
> to pick. Desktop app (Tauri) + web UI + CLI + OpenAI-compatible API. Everything lives in one
> ledger-tracked folder (`~/.meowai`) with doctor/repair. macOS arm64 DMG in releases; built
> from Rust + React, llama.cpp runtime is MIT. Feedback and benchmarks welcome.

## Things to avoid

- Don't claim "faster than llama.cpp kernels" — MeowAI *orchestrates* llama.cpp and adds
  speculative decoding / caching / streaming profiles; say "faster than default llama.cpp settings".
- Don't post the same link to five subreddits the same hour; space posts out and tailor the angle.
- Don't buy backlinks or use auto-submission bots.
- Don't link Buy Me a Coffee until the handle exists; GitHub Sponsors is muted on the site until
  the sponsor profile is live; crypto wallets are in `site/donate.json`.

## Tracking

- UTM-tag landing-page links where allowed (e.g. `?utm_source=reddit&utm_medium=post`).
- Watch GitHub stars/forks/clones (Insights → Traffic) and release download counts after each post.
- Keep a `CHANGELOG.md` entry and a GitHub Release for every version so early visitors see momentum.
