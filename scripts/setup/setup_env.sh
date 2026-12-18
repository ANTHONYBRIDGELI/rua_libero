#!/usr/bin/env bash
# Create a Python virtual environment and install runtime dependencies.
#
# Usage:
#   bash scripts/setup/setup_env.sh
#   bash scripts/setup/setup_env.sh --venv .venv --python python3.12
#   bash scripts/setup/setup_env.sh --skip-genesis
#
# Notes:
# * Genesis 1.5.0 requires Python >= 3.12, < 3.15.
# * On Linux with NVIDIA GPU, install the CUDA driver first and ensure EGL/OpenGL
#   libraries are available (e.g. `sudo apt-get install -y libgl1 libegl1 libosmesa6`).
# * Set MUJOCO_GL=egl for headless rendering.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-}"
INSTALL_GENESIS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      VENV_DIR="$2"; shift 2 ;;
    --python)
      PYTHON_BIN="$2"; shift 2 ;;
    --skip-genesis)
      INSTALL_GENESIS=0; shift ;;
    -h|--help)
      sed -n '1,16p' "$0"; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$PYTHON_BIN" ]]; then
  for cand in python3.12 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$cand")"
      break
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "[setup_env] No Python interpreter found; install Python 3.12 or pass --python" >&2
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import sys
major, minor = sys.version_info[:2]
if not ((major == 3 and 12 <= minor < 15)):
    raise SystemExit(f"[setup_env] Genesis 1.5.0 requires Python >=3.12,<3.15; got {major}.{minor}")
PY

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[setup_env] Creating virtual environment at $VENV_DIR using $PYTHON_BIN"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  echo "[setup_env] Reusing virtual environment at $VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
echo "[setup_env] Upgrading pip/setuptools/wheel"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

echo "[setup_env] Installing requirements from scripts/setup/requirements.txt"
"$VENV_PY" -m pip install -r "$ROOT/scripts/setup/requirements.txt"

if [[ "$INSTALL_GENESIS" -eq 1 ]]; then
  if [[ -f "$ROOT/genesis-world/pyproject.toml" ]]; then
    echo "[setup_env] Installing Genesis 1.5.0 source in editable mode (with dependencies)"
    "$VENV_PY" -m pip install -e "$ROOT/genesis-world"
  else
    echo "[setup_env] WARNING: genesis-world/ not found; run scripts/setup/download_genesis.sh first, then:" >&2
    echo "             $VENV_PY -m pip install -e genesis-world" >&2
  fi
fi

echo "[setup_env] Done."
echo "[setup_env] Activate with: source $VENV_DIR/bin/activate"
echo "[setup_env] For headless MuJoCo/Genesis rendering set: export MUJOCO_GL=egl"
