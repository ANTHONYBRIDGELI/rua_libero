#!/usr/bin/env bash
# One-shot bootstrap for a fresh checkout of deepseek_rua.
#
# Restores ignored / non-tracked runtime directories (except models/):
#   * genesis-world/   Genesis 1.5.0 source (pinned tag)
#   * datasets/        LIBERO HDF5 demos referenced by scripts/config/libero_vision_tasks.yaml
#   * assets/          unmodified third-party LIBERO / robosuite / UR5e / Robotiq assets
#   * .venv/           Python virtual environment + dependencies
#   * .secrets/        .secrets/opencode_go.key placeholder (user supplies DeepSeek API key)
#   * output/          runtime output directory
#
# Usage:
#   bash scripts/setup/bootstrap.sh
#   bash scripts/setup/bootstrap.sh --suites libero_object
#   bash scripts/setup/bootstrap.sh --skip-env --python /path/to/python
#   HTTPS_PROXY=http://host:port bash scripts/setup/bootstrap.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SKIP_ENV=0
SKIP_GENESIS=0
SKIP_DATA=0
SKIP_ASSETS=0
FORCE_ASSETS=0
SUITES="${LIBERO_SUITES:-libero_object,libero_spatial}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-}"
PROXY="${HTTPS_PROXY:-${https_proxy:-}}"
FORCE_DATA=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-env) SKIP_ENV=1; shift ;;
    --skip-genesis) SKIP_GENESIS=1; shift ;;
    --skip-data) SKIP_DATA=1; shift ;;
    --skip-assets) SKIP_ASSETS=1; shift ;;
    --force-assets) FORCE_ASSETS=1; shift ;;
    --suites) SUITES="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --proxy) PROXY="$2"; shift 2 ;;
    --force-data) FORCE_DATA=1; shift ;;
    -h|--help)
      sed -n '1,22p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "=== [1/7] Directories ==="
mkdir -p "$ROOT/output" "$ROOT/.secrets" "$ROOT/datasets/raw/libero_source"
chmod 700 "$ROOT/.secrets" 2>/dev/null || true
if [[ ! -f "$ROOT/.secrets/opencode_go.key" ]]; then
  cat > "$ROOT/.secrets/README.txt" <<'EOF'
Place your OpenCode Go API key here as `opencode_go.key` (one line, no quotes),
or export OPENCODE_GO_API_KEY in your shell. This directory is git-ignored.
EOF
  echo "[secrets] WARNING: $ROOT/.secrets/opencode_go.key is missing."
  echo "[secrets] Put your DeepSeek/OpenCode Go key there or export OPENCODE_GO_API_KEY."
fi

if [[ "$SKIP_GENESIS" -eq 0 ]]; then
  echo "=== [2/7] Genesis 1.5.0 source ==="
  bash "$ROOT/scripts/setup/download_genesis.sh"
else
  echo "=== [2/7] Genesis source (skipped) ==="
fi

echo "=== [3/7] Python environment & dependencies ==="
if [[ "$SKIP_ENV" -eq 0 ]]; then
  EXTRA=()
  if [[ -n "$PYTHON_BIN" ]]; then EXTRA+=(--python "$PYTHON_BIN"); fi
  bash "$ROOT/scripts/setup/setup_env.sh" --venv "$VENV_DIR" "${EXTRA[@]}"
  PY="$VENV_DIR/bin/python"
else
  echo "[env] skipped; using existing Python"
  if [[ -n "$PYTHON_BIN" ]]; then
    PY="$PYTHON_BIN"
  elif [[ -x "$VENV_DIR/bin/python" ]]; then
    PY="$VENV_DIR/bin/python"
  else
    PY="$(command -v python3.12 || command -v python3)"
  fi
  echo "[env] python: $PY"
fi

echo "=== [4/7] LIBERO datasets (suites=$SUITES) ==="
if [[ "$SKIP_DATA" -eq 0 ]]; then
  DATA_ARGS=(--suites "$SUITES")
  if [[ -n "$PROXY" ]]; then DATA_ARGS+=(--proxy "$PROXY"); fi
  if [[ "$FORCE_DATA" -eq 1 ]]; then DATA_ARGS+=(--force); fi
  "$PY" "$ROOT/scripts/setup/download_data.py" "${DATA_ARGS[@]}"
else
  echo "[data] skipped"
fi

echo "=== [5/7] Third-party model assets ==="
if [[ "$SKIP_ASSETS" -eq 0 ]]; then
  ASSET_ARGS=()
  if [[ -n "$PROXY" ]]; then ASSET_ARGS+=(--proxy "$PROXY"); fi
  if [[ "$FORCE_ASSETS" -eq 1 ]]; then ASSET_ARGS+=(--force); fi
  "$PY" "$ROOT/scripts/setup/restore_assets.py" "${ASSET_ARGS[@]}"
else
  echo "[assets] skipped"
fi

echo "=== [6/7] Verify assets ==="
for d in assets/libero_assets assets/libero_bddl assets/objects assets/libero_source_assets; do
  if [[ ! -d "$ROOT/$d" ]]; then
    echo "[assets] MISSING required asset directory: $d (run restore_assets.py or re-clone)" >&2
    exit 1
  fi
done
echo "[assets] OK"

echo "=== [7/7] Environment check ==="
"$PY" "$ROOT/scripts/setup/check_env.py" --suites "$SUITES" || {
  echo "[check] Some checks failed; fix the reported items and re-run bootstrap/check_env." >&2
}

cat <<EOF

Bootstrap complete.
Next steps:
  1. Put your OpenCode Go key at .secrets/opencode_go.key (or export OPENCODE_GO_API_KEY).
  2. Activate the environment: source "$VENV_DIR/bin/activate"
     (or use your own Python, e.g. /path/to/python)
  3. Export MUJOCO_GL=egl for headless GPU rendering.
  4. Run an evaluation, e.g.:
       python -m scripts.libero.vision_eval --make-plan --env-plan output/libero_vision/env_plan.json --n-envs 4
       python -m scripts.libero.vision_eval --prompt-file scripts/libero/prompts/vision_student_v9.txt \\
         --prompt-version v9 --suites libero_object --env-limit 1 --num-workers 1
EOF
