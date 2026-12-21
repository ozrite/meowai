# Platforms & universality

MeowAI is designed as one portable Rust daemon + one React web UI + one Tauri v2 desktop
shell, so the same codebase runs on macOS, Linux and Windows. **This release is verified
end-to-end on macOS (Apple Silicon, 16 GB M3).** The other platforms share the same code
and are listed below with their exact build path and current verification status.

## Support matrix

| Platform | Daemon (`meowd`) | Web UI | Desktop shell (Tauri) | Status |
| --- | --- | --- | --- | --- |
| macOS 14+ arm64 (M1–M4+) | ✅ | ✅ | ✅ `.app` + `.dmg` | **Verified end-to-end** (this release) |
| macOS x64 (Intel) | ✅ builds from source | ✅ | ✅ `cargo tauri build --target x86_64-apple-darwin` | Source-supported; runtime asset mapped in `bootstrap-llama.sh` |
| Linux x64 / arm64 | ✅ builds from source | ✅ | ✅ `.deb` / `.AppImage` | Source-supported; runtime assets mapped (`ubuntu-x64`, `ubuntu-arm64`); CI template runs tests on Ubuntu |
| Windows x64 / arm64 | ✅ builds from source | ✅ | ✅ `.msi` / NSIS | Source-supported; runtime asset mapped (`win-cpu-x64`, `win-cpu-arm64`); CI template runs tests on Windows |

What "portable" means in the code:

- **Data root**: `MEOWAI_HOME` → `%USERPROFILE%\.meowai` on Windows → `$HOME/.meowai` on
  macOS/Linux; no hard-coded home paths.
- **Runtime discovery**: `MEOWAI_LLAMA_SERVER` → `<home>/bin/llama/llama-server[.exe]` →
  `./.runtime/llama/llama-server[.exe]` → `PATH`; `.exe` suffixes handled by `cfg(windows)`.
- **Desktop shell**: sidecar name (`meowd` / `meowd.exe`), bundled runtime paths
  (`Contents/Resources/llama` on macOS, `resources/llama` on Windows/Linux), and graceful stop
  (`SIGTERM` on Unix, `Child::kill` on Windows) are platform-aware.
- **Hardware detection**: Apple unified memory + Metal on macOS, NVIDIA/AMD/Intel GPU probes
  elsewhere, CPU/RAM/disk through `sysinfo` on every OS.
- **Engine**: `llama-server` platform binaries come from the official llama.cpp releases
  (Metal on Apple Silicon, CUDA/Vulkan/CPU builds on Linux/Windows); `scripts/bootstrap-llama.sh`
  maps macOS arm64/x64, Linux x64/arm64 and Windows x64/arm64 (CPU zip) automatically.
- **Web UI**: plain browser app; keyboard shortcut shows ⌘ or Ctrl by platform; runs in any
  modern browser and in the Tauri webview.
- **CLI**: `meowd` is a native binary everywhere. The convenience wrapper `scripts/meowai` is a
  bash script (macOS/Linux, and Git Bash/WSL on Windows).

## Build per platform

Prerequisites: Rust stable (rustup), Node 22+ with npm, and for the desktop shell the
[Tauri v2 system prerequisites](https://v2.tauri.app/start/prerequisites/) for your OS
(macOS: Xcode Command Line Tools; Windows: WebView2 + MSVC build tools; Linux: webkit2gtk, etc.).

### macOS

```bash
cargo build --release -p meowd
npm install && npm run build
scripts/bootstrap-llama.sh           # installs llama.cpp into ~/.meowai/bin/llama
./target/release/meowd serve         # http://127.0.0.1:18787
scripts/build-desktop.sh             # MeowAI.app + DMG in apps/desktop/src-tauri/target/release/bundle/
```

### Linux (x64 / arm64)

```bash
cargo build --release -p meowd
npm install && npm run build
scripts/bootstrap-llama.sh           # llama-<build>-bin-ubuntu-x64|arm64.tar.gz
./target/release/meowd serve
# Desktop:
npm run tauri:build --workspace @meowai/desktop   # .deb / .AppImage
```

For NVIDIA GPUs, download a CUDA llama.cpp release asset and point
`MEOWAI_LLAMA_ARCHIVE=/path/to/archive.tar.gz scripts/bootstrap-llama.sh --force` (the bundled
CPU/Ubuntu asset is the default).

### Windows (x64 / arm64)

Run the commands in PowerShell (native build) with Git Bash or WSL available for the optional
bash wrapper scripts:

```powershell
cargo build --release -p meowd
npm install; npm run build
$env:MEOWAI_HOME = "$env:USERPROFILE\.meowai"
# Download llama-b13515-bin-win-cpu-x64.zip (or a CUDA/Vulkan build) from
# https://github.com/ggml-org/llama.cpp/releases and extract llama-server.exe + DLLs to
# %USERPROFILE%\.meowai\bin\llama\
.\target\release\meowd.exe serve          # http://127.0.0.1:18787
npm run tauri:build --workspace @meowai/desktop   # MSI / NSIS installer
```

With Git Bash/WSL, `scripts/bootstrap-llama.sh` also handles the Windows CPU zip automatically.

## Automated checks across OSes

`docs/ci/ci.yml` is the GitHub Actions template: `cargo test --workspace` (plus clippy on
Ubuntu), web typecheck/build on Ubuntu, and shell syntax checks. It runs on
`ubuntu-latest`, `macos-latest` and `windows-latest`. Copy it into `.github/workflows/` from a
session with the `workflow` scope (see `docs/ci/README.md`).

Local equivalents:

```bash
cargo test --workspace        # 24 tests, platform-independent logic
npm run typecheck && npm run build
bash -n scripts/meowai scripts/bootstrap-llama.sh scripts/build-desktop.sh scripts/deploy-pages.sh
```

## Known gaps on non-macOS platforms

- Prebuilt installers are currently published for **macOS Apple Silicon** only; Linux/Windows
  builds come from source with the steps above until CI runners publish artifacts.
- GPU acceleration on Linux/Windows depends on choosing the matching llama.cpp release asset
  (CUDA / Vulkan / ROCm); the default bootstrap mapping installs the CPU build.
- `scripts/meowai`, `scripts/bootstrap-llama.sh`, `scripts/build-desktop.sh` and
  `scripts/deploy-pages.sh` are bash scripts. Native `meowd` and the Tauri app need no shell.
- Code signing/notarization is not set up on any platform yet.
