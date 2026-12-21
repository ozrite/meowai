#!/usr/bin/env bash
# MeowAI — install the open-source llama.cpp runtime into the MeowAI home.
#
# Everything stays inside $MEOWAI_HOME (default ~/.meowai):
#   downloads/llama-runtime.tar.gz  temporary download, removed on success
#   bin/llama/                      extracted llama-server + libraries
#
# Usage:
#   scripts/bootstrap-llama.sh [--force] [--version-b13515]
#
# Environment:
#   MEOWAI_HOME            MeowAI root folder (default ~/.meowai)
#   MEOWAI_LLAMA_BUILD     llama.cpp release tag number (default b13515, or "latest")
#   MEOWAI_LLAMA_ASSET     override the release asset name (e.g. llama-b13515-bin-macos-arm64.tar.gz)
#   MEOWAI_LLAMA_URL       override the full download URL
#   MEOWAI_LLAMA_ARCHIVE   install from an already-downloaded local archive
#   GITHUB_TOKEN           optional token for GitHub API rate limits when resolving "latest"
set -euo pipefail

HOME_DIR="${MEOWAI_HOME:-$HOME/.meowai}"
BUILD="${MEOWAI_LLAMA_BUILD:-b13515}"
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --build=*) BUILD="${arg#*=}" ;;
    -h|--help)
      sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "bootstrap-llama: unknown option $arg" >&2; exit 2 ;;
  esac
done

say()  { printf '  %s\n' "$*"; }
fail() { printf 'bootstrap-llama: %s\n' "$*" >&2; exit 1; }

uname_s="$(uname -s)"
uname_m="$(uname -m)"

if [ -z "${MEOWAI_LLAMA_ASSET:-}" ] && [ -z "${MEOWAI_LLAMA_ARCHIVE:-}" ] && [ -z "${MEOWAI_LLAMA_URL:-}" ]; then
  case "$uname_s-$uname_m" in
    Darwin-arm64)  MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-macos-arm64.tar.gz" ;;
    Darwin-x86_64) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-macos-x64.tar.gz" ;;
    Linux-x86_64)  MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-ubuntu-x64.tar.gz" ;;
    Linux-aarch64|Linux-arm64) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-ubuntu-arm64.tar.gz" ;;
    MINGW*|MSYS*|CYGWIN*)
      case "$uname_m" in
        x86_64|amd64) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-win-cpu-x64.zip" ;;
        aarch64|arm64) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-win-cpu-arm64.zip" ;;
        *) fail "no prebuilt Windows runtime mapping for $uname_m. Set MEOWAI_LLAMA_ARCHIVE=/path/to/llama.zip." ;;
      esac
      ;;
    *)
      fail "no prebuilt runtime mapping for $uname_s $uname_m. Set MEOWAI_LLAMA_ARCHIVE=/path/to/llama.tar.gz or MEOWAI_LLAMA_SERVER=/path/to/llama-server."
      ;;
  esac
fi

DEST="$HOME_DIR/bin/llama"
mkdir -p "$DEST" "$HOME_DIR/downloads" "$HOME_DIR/logs"

if [ "$FORCE" -eq 0 ] && [ -x "$DEST/llama-server" ]; then
  say "llama.cpp runtime already installed at $DEST ($("$DEST/llama-server" --version 2>/dev/null | head -1))"
  say "Use --force to reinstall."
  exit 0
fi

if [ -n "${MEOWAI_LLAMA_URL:-}" ]; then
  URL="$MEOWAI_LLAMA_URL"
  ARCHIVE="$HOME_DIR/downloads/llama-runtime.tar.gz"
  FROM_LOCAL=0
elif [ -n "${MEOWAI_LLAMA_ARCHIVE:-}" ]; then
  ARCHIVE="$MEOWAI_LLAMA_ARCHIVE"
  URL=""
  FROM_LOCAL=1
else
  if [ "$BUILD" = "latest" ]; then
    api="https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    if command -v curl >/dev/null 2>&1; then
      tag=$(curl -fsSL ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} "$api" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1) || true
    fi
    [ -n "${tag:-}" ] || fail "could not resolve the latest llama.cpp release (set MEOWAI_LLAMA_BUILD=b13515 explicitly)"
    BUILD="$tag"
    case "$uname_s-$uname_m" in
      Darwin-arm64)  MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-macos-arm64.tar.gz" ;;
      Darwin-x86_64) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-macos-x64.tar.gz" ;;
      Linux-x86_64)  MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-ubuntu-x64.tar.gz" ;;
      Linux-aarch64|Linux-arm64) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-ubuntu-arm64.tar.gz" ;;
      MINGW*|MSYS*|CYGWIN*) MEOWAI_LLAMA_ASSET="llama-${BUILD}-bin-win-cpu-x64.zip" ;;
    esac
  fi
  URL="${MEOWAI_LLAMA_MIRROR:-https://github.com/ggml-org/llama.cpp/releases/download/${BUILD}}/${MEOWAI_LLAMA_ASSET}"
  ARCHIVE="$HOME_DIR/downloads/llama-runtime.tar.gz"
  FROM_LOCAL=0
fi

# Zip archives come from Windows release assets; tar.gz from everything else.
FORMAT="tar.gz"
case "$ARCHIVE" in *.zip) FORMAT="zip" ;; esac
if [ "$FROM_LOCAL" -eq 0 ]; then
  case "$URL" in *.zip)
    FORMAT="zip"
    ARCHIVE="$HOME_DIR/downloads/llama-runtime.zip"
    ;;
  esac
fi

say "Installing llama.cpp ${BUILD} into $DEST"
if [ "$FROM_LOCAL" -eq 0 ]; then
  say "Fetching $URL"
  if ! curl -fL --retry 3 --retry-delay 2 -C - -o "$ARCHIVE" "$URL"; then
    rm -f "$ARCHIVE"
    fail "download failed. Check your network, or pass MEOWAI_LLAMA_ARCHIVE=/path/to/archive."
  fi
fi

STAGE="$HOME_DIR/downloads/llama-stage.$$"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

say "Extracting archive"
if [ "$FORMAT" = "zip" ]; then
  command -v unzip >/dev/null 2>&1 || fail "zip archive needs unzip (or pass a .tar.gz release asset via MEOWAI_LLAMA_ASSET)."
  unzip -q -o "$ARCHIVE" -d "$STAGE"
else
  tar -xzf "$ARCHIVE" -C "$STAGE"
fi

# Release archives wrap everything in a single top-level folder; flatten it.
inner="$STAGE"
if [ "$(find "$STAGE" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')" = "1" ] && [ -z "$(find "$STAGE" -mindepth 1 -maxdepth 1 -type f | head -1)" ]; then
  inner="$(find "$STAGE" -mindepth 1 -maxdepth 1 -type d | head -1)"
fi
if [ ! -f "$inner/llama-server" ] && [ ! -f "$inner/llama-server.exe" ]; then
  fail "archive did not contain llama-server"
fi

# Remove stale runtime files, then copy the new tree into place atomically-ish.
rm -rf "$DEST"
mv "$inner" "$DEST"
find "$DEST" -type f \( -name 'llama-server*' -o -name '*.dylib' -o -name '*.so*' -o -name '*.dll' \) -exec chmod +x {} + 2>/dev/null || true

if [ "$FROM_LOCAL" -eq 0 ] && [ -f "$ARCHIVE" ]; then
  rm -f "$ARCHIVE"
fi

say "Installed: $("$DEST/llama-server" --version 2>/dev/null | head -1)"
say "Runtime folder: $DEST ($(du -sh "$DEST" 2>/dev/null | awk '{print $1}'))"
