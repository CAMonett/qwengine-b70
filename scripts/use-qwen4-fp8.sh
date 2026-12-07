#!/usr/bin/env bash
# Configure qwengine-b70 to run a block-128 FP8 Qwen4-35B-A3B checkpoint
# (default: slugger2333/Qwen4-35B-A3B-FP8-Abliterated, quantized FP8->NVFP4 on GPU at load).
# Pass --model-dir <path> and/or --model-id <id> to point at any Qwen4-35B-A3B FP8 checkpoint.
set -euo pipefail

SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
DIR="$(cd -- "$(dirname -- "$SELF")" && pwd -P)"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"

MODELS_ROOT="${QWENGINE_MODELS_ROOT:-}"
if [[ -z "$MODELS_ROOT" && -r "$CONFIG" ]]; then
  MODELS_ROOT="$(bash -c 'source "$1" >/dev/null 2>&1 || true; printf "%s" "${QWENGINE_MODELS_ROOT:-}"' _ "$CONFIG")"
fi
MODELS_ROOT="${MODELS_ROOT:-$HOME/models/qwengine}"

# Auto-detect common local FP8 checkpoint paths (overridable via --model-dir).
MODEL_DIR="$MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated"
for cand in \
  "$MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated" \
  "$MODELS_ROOT/Qwen4-35B-A3B-FP8-Abliterated" \
  "$HOME/models/models/Qwen4-35B-A3B-FP8-Abliterated" \
  "$MODELS_ROOT/qwen4-35b-a3b-fp8" \
  "$MODELS_ROOT/Qwen4-35B-A3B-FP8" \
  "$HOME/models/models/Qwen4-35B-A3B-FP8"; do
  if [[ -f "$cand/config.json" ]]; then
    MODEL_DIR="$cand"
    break
  fi
done

exec "$DIR/configure-variant.sh" \
  --prog-name "$(basename -- "$0")" \
  --variant "Qwen4-35B-A3B FP8 (load-time FP8->NVFP4)" \
  --model-dir "$MODEL_DIR" \
  --model-id "qwen4-35b-a3b-fp8-abliterated" \
  --default-prewarm-ple "sync" \
  "$@"
