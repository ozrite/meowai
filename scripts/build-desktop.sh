#!/usr/bin/env bash
# Build the MeowAI desktop app (.app + .dmg on macOS) with everything bundled:
#   - target/release/meowd as a sidecar binary
#   - the pinned llama.cpp runtime in resources/llama
#   - the built web UI (frontendDist -> apps/web/dist)
#
# Usage: scripts/build-desktop.sh [--bundles app,dmg] [extra tauri args]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -t 1 ]; then C_OK="\033[32m"; C_ERR="\033[31m"; C_DIM="\033[2m"; C_0="\033[0m"; else C_OK=""; C_ERR=""; C_DIM=""; C_0=""; fi
ok()   { printf "${C_OK}✓${C_0} %s\n" "$*"; }
info() { printf "${C_DIM}→${C_0} %s\n" "$*"; }
die()  { printf "${C_ERR}✗ %s${C_0}\n" "$*" >&2; exit 1; }

command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null 2>&1 || die "Rust toolchain not found (https://rustup.rs)"
[ -d node_modules/@tauri-apps/cli ] || npm install --no-audit --no-fund

TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
[ -n "$TRIPLE" ] || die "Could not determine Rust host target triple"

EXE_SUFFIX=""
case "$TRIPLE" in *windows*) EXE_SUFFIX=".exe" ;; esac

info "Building meowd (release)…"
cargo build --release -p meowd

mkdir -p apps/desktop/src-tauri/binaries
SIDECAR="apps/desktop/src-tauri/binaries/meowd-${TRIPLE}${EXE_SUFFIX}"
cp "target/release/meowd${EXE_SUFFIX}" "$SIDECAR"
chmod +x "$SIDECAR"
ok "Sidecar staged: $SIDECAR"

# Stage the llama.cpp runtime. Prefer the dev home's copy, else the release
# home, else download the pinned build through bootstrap-llama.sh.
DEV_HOME="$ROOT/.meowai"
USER_HOME_DIR="${HOME}/.meowai"
LLAMA_SRC=""
for candidate in "${MEOWAI_HOME:-}" "$DEV_HOME" "$USER_HOME_DIR"; do
  [ -n "$candidate" ] || continue
  if [ -f "$candidate/bin/llama/llama-server${EXE_SUFFIX}" ]; then
    LLAMA_SRC="$candidate/bin/llama"
    break
  fi
done
if [ -z "$LLAMA_SRC" ]; then
  info "llama.cpp runtime not found in a MeowAI home; fetching pinned build…"
  STAGE_HOME="$(mktemp -d)"
  MEOWAI_HOME="$STAGE_HOME" "$ROOT/scripts/bootstrap-llama.sh"
  LLAMA_SRC="$STAGE_HOME/bin/llama"
fi

RES_DIR="apps/desktop/src-tauri/resources"
rm -rf "$RES_DIR/llama"
mkdir -p "$RES_DIR/llama"
cp -R "$LLAMA_SRC/." "$RES_DIR/llama/"
ok "llama.cpp runtime staged: $RES_DIR/llama ($(du -sh "$RES_DIR/llama" | awk '{print $1}'))"

# Stage the built web UI so the installed daemon serves the app itself
# (Contents/Resources/web) instead of reaching into the source checkout.
WEB_DIST="$ROOT/apps/web/dist"
if [ ! -f "$WEB_DIST/index.html" ]; then
  err "apps/web/dist is missing — the web build step above did not produce index.html"
  exit 1
fi
rm -rf "$RES_DIR/web"
mkdir -p "$RES_DIR/web"
cp -R "$WEB_DIST/." "$RES_DIR/web/"
ok "web UI staged: $RES_DIR/web ($(du -sh "$RES_DIR/web" | awk '{print $1}'))"

info "Bundling desktop app with Tauri…"
npm run tauri:build --workspace @meowai/desktop -- "$@"

BUNDLE_DIR="apps/desktop/src-tauri/target/release/bundle"
echo
ok "Desktop build finished. Artifacts:"
find "$BUNDLE_DIR" -maxdepth 3 \( -name '*.dmg' -o -name '*.app' -o -name '*.msi' -o -name '*.deb' -o -name '*.AppImage' \) -print 2>/dev/null | sed "s|^|  ${C_DIM}${ROOT}/|; s|\$|${C_0}|"
