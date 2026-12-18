#!/usr/bin/env bash
# Download the Genesis 1.5.0 source tree into ./genesis-world (git clone with zip fallback).
#
# Usage:
#   bash scripts/setup/download_genesis.sh
#   GENESIS_REF=v1.5.0 HTTPS_PROXY=http://host:port bash scripts/setup/download_genesis.sh
#   bash scripts/setup/download_genesis.sh --force
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$ROOT/genesis-world"
REF="${GENESIS_REF:-v1.5.0}"
REPO_URL="${GENESIS_REPO_URL:-https://github.com/Genesis-Embodied-AI/Genesis.git}"
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--dest PATH] [--ref TAG] [--force]"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -f "$DEST/genesis/version.py" && "$FORCE" -ne 1 ]]; then
  echo "[genesis] Already present: $DEST (use --force to re-download)"
  exit 0
fi
if [[ "$FORCE" -eq 1 && -d "$DEST" ]]; then
  rm -rf "$DEST"
fi

mkdir -p "$(dirname "$DEST")"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/rua_genesis.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if command -v git >/dev/null 2>&1; then
  echo "[genesis] Cloning $REPO_URL @ $REF -> $DEST"
  if git clone --depth 1 --branch "$REF" "$REPO_URL" "$TMP/repo"; then
    mv "$TMP/repo" "$DEST"
    [[ -f "$DEST/genesis/version.py" ]] && { echo "[genesis] Done: $DEST"; exit 0; }
  else
    echo "[genesis] git clone failed; trying archive download..." >&2
  fi
fi

URL="https://github.com/Genesis-Embodied-AI/Genesis/archive/refs/tags/${REF}.zip"
echo "[genesis] Downloading $URL"
mkdir -p "$TMP/repo"
if command -v curl >/dev/null 2>&1; then
  curl -fL --retry 5 --connect-timeout 20 "$URL" -o "$TMP/genesis.zip"
else
  python3 - "$URL" "$TMP/genesis.zip" <<'PY'
import shutil, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=60) as r, open(sys.argv[2], "wb") as f:
    shutil.copyfileobj(r, f, 1024 * 1024)
PY
fi
python3 - "$TMP/genesis.zip" "$TMP/unpack" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    z.extractall(sys.argv[2])
PY
SRC="$(find "$TMP/unpack" -maxdepth 1 -mindepth 1 -type d | head -n 1)"
[[ -n "$SRC" ]] || { echo "[genesis] Archive extraction failed" >&2; exit 1; }
mv "$SRC" "$DEST"
[[ -f "$DEST/genesis/version.py" ]] || { echo "[genesis] Invalid Genesis source at $DEST" >&2; exit 1; }
echo "[genesis] Done: $DEST"
