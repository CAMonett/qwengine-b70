#!/usr/bin/env bash
# Configure qwengine-b70 to run the abliterated satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated (v2) checkpoint.
set -euo pipefail

SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
DIR="$(cd -- "$(dirname -- "$SELF")" && pwd -P)"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"

MODELS_ROOT="${QWENGINE_MODELS_ROOT:-}"
if [[ -z "$MODELS_ROOT" && -r "$CONFIG" ]]; then
  MODELS_ROOT="$(bash -c 'source "$1" >/dev/null 2>&1 || true; printf "%s" "${QWENGINE_MODELS_ROOT:-}"' _ "$CONFIG")"
fi
MODELS_ROOT="${MODELS_ROOT:-$HOME/models/qwengine}"

exec "$DIR/configure-variant.sh" \
  --prog-name "$(basename -- "$0")" \
  --variant "Qwen4-35B-A3B NVFP4 Abliterated (v2)" \
  --model-dir "$MODELS_ROOT/qwen4-35b-a3b-nvfp4-abliterated" \
  --model-id "qwen4-35b-a3b-abliterated" \
  --default-prewarm-ple "sync" \
  "$@"
