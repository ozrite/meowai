# Contributing to MeowAI

Thanks for wanting to make local inference better! MeowAI is MIT-licensed and contributions of all sizes are welcome — code, docs, themes, presets, testing on your hardware, or bug reports.

## Ground rules
- Be kind and constructive (standard open-source etiquette).
- Open an issue to discuss large changes before sending a huge PR.
- Never commit secrets, API keys, personal model paths, or anything inside `~/.meowai` / `.meowai`.
- Security issues go through [SECURITY.md](SECURITY.md), not public issues.

## Development setup
Requirements: Rust stable (1.85+), Node.js 20+ (npm), and optionally Python 3 for icons.

```bash
git clone https://github.com/ozrite/meowai.git
cd meowai
cargo test --workspace                 # Rust unit tests
cargo build -p meowd                   # daemon + CLI
npm install
npm run typecheck                      # strict TypeScript
npm run build                          # builds apps/web/dist
./target/debug/meowd serve             # serves the built UI at 127.0.0.1:18787 (dev home: .meowai/)
```

To run the real engine locally, install the pinned llama.cpp runtime into your home:
`scripts/bootstrap-llama.sh` (or let `scripts/meowai setup` do everything).

Desktop app (optional, macOS/Linux/Windows):
```bash
npm run dev:desktop                    # Tauri dev window
scripts/build-desktop.sh               # self-contained MeowAI.app + .dmg (macOS)
```

## Where things live
| Path | What |
| --- | --- |
| `crates/meow-core/src/` | config, hardware, gguf, fit, db ledger, inventory/doctor, keys, hub, engine, stream planner, tools/MCP, server (Axum) |
| `crates/meowd/src/main.rs` | daemon + CLI entry point |
| `apps/web/src/` | React 19 + Vite UI (`pages/`, `components/`, `api.ts`, `types.ts`) |
| `apps/desktop/` | Tauri v2 shell; bundles `meowd`, web UI, and llama.cpp runtime |
| `site/` | Static landing page deployed to GitHub Pages (donate wallets in `site/donate.json`) |
| `docs/` | Architecture, API, agent tools, Stream Engine, extending, roadmap |
| `scripts/` | `meowai` CLI wrapper, runtime bootstrap, desktop build, demo MCP server |

## Coding style
- **Rust:** `cargo fmt --all`, keep new code warning-free, add unit tests for logic (pure functions preferred). Run `cargo clippy --workspace --all-targets` if you have it installed.
- **Web:** strict TypeScript (`noUnusedLocals`), no new heavy dependencies — plain CSS + inline icons keep the app fast. Use the existing CSS variables/themes in `apps/web/src/styles.css`.
- **Docs:** update the matching file in `docs/` (or `README.md`) when behavior or API shapes change.
- **Ledger invariant:** every on-disk artifact must remain represented in `db/meowai.db` and be reconcilable via `doctor` / `repair`. Never write outside `MEOWAI_HOME` except for explicitly user-requested paths.

## Pull requests
1. Fork the repo and branch from `main` (e.g. `fix/hub-shards`, `feat/theme-ocean`).
2. Keep each PR focused; include what changed and how you tested it (OS, hardware, `cargo test` output).
3. Make sure `cargo test --workspace`, `npm run typecheck`, and `npm run build` pass.
4. Update docs/screenshots when the UI changes.
5. New presets/themes/tools: prefer small declarative changes (see `docs/extending.md`).

## Reporting bugs
Include:
- MeowAI version (`meowd --version`), OS + CPU/GPU, RAM,
- steps to reproduce,
- what you expected vs. what happened,
- the output of `meowd doctor` (redact paths if you like) and relevant lines from `~/.meowai/logs/llama-server.log`.

For model-fit problems, include the model repo, quant, and the Fit Engine label you saw.

## Releases (maintainers)
1. Merge to `main`; the landing page is redeployed with `./scripts/deploy-pages.sh` (pushes `site/` to the `gh-pages` branch that Pages serves). CI/Pages templates live in `docs/ci/`; a token with the GitHub `workflow` scope (`gh auth refresh -h github.com -s workflow`) can restore them to `.github/workflows/` to run CI automatically.
2. macOS: `scripts/build-desktop.sh` → DMG at `apps/desktop/src-tauri/target/release/bundle/dmg/MeowAI_<version>_aarch64.dmg`.
3. Tag + publish a GitHub Release with:
   - `MeowAI_<version>_aarch64.dmg` and a copy named `MeowAI_aarch64.dmg` (stable name used by the landing page download button),
   - `SHA256SUMS.txt` (same stable name),
   - short release notes (features, fixes, known limitations).
4. Update version strings in `Cargo.toml` / `package.json` files and link the release notes.
5. Landing page assets live in `site/`; wallet/sponsor settings in `site/donate.json`.

By contributing you agree your contributions are licensed under the MIT License. 🐾
