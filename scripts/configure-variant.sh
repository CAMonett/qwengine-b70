#!/usr/bin/env bash
# Shared helper to configure ~/.config/qwengine-b70/env for a Qwen4 variant.
# Normally invoked via use-qwen4-stock.sh or use-qwen4-abliterated.sh, or directly:
#   configure-variant.sh --model-dir /path/to/model --model-id my-id [options]
set -euo pipefail

SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
ROOT="$(cd -- "$(dirname -- "$SELF")/.." && pwd -P)"
QWENGINE="$ROOT/scripts/qwengine"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"
CONFIG_DIR="$(dirname -- "$CONFIG")"
MODELS_ROOT="${QWENGINE_MODELS_ROOT:-$HOME/models/qwengine}"
DEFAULT_DFLASH="$MODELS_ROOT/qwen4-35b-a3b-dflash2"

VARIANT_NAME=""
MODEL_DIR=""
MODEL_ID=""
DFLASH_DIR=""
DFLASH_SET=0

OPT_HOST=""
OPT_PORT=""
OPT_CTX=""
OPT_TP=""
OPT_DEVICES=""
OPT_DEVICE=""
OPT_PREFILL_CHUNK=""
OPT_SNAPSHOTS=""
OPT_EXTRA_ARGS=""
OPT_EXTRA_SET=0
OPT_SYCL_GRAPH=""
OPT_SYCL_GRAPH_SET=0
OPT_PREWARM_PLE=""
OPT_PREWARM_PLE_SET=0
DEFAULT_PREWARM_PLE=""
DRY_RUN=0
ACTION=""

usage() {
  local prog="${1:-$(basename -- "$0")}"
  cat <<HELP
Usage: $prog [options]

Configures $CONFIG for this Qwen4 variant while preserving any existing
HOST, PORT, QWENGINE_CTX, QWENGINE_TP, and other runtime settings.

Options:
  --host <ip>          Bind address (e.g. 127.0.0.1, 0.0.0.0, or a LAN IP)
  --port <port>        Listen port (e.g. 8002)
  --ctx <tokens>       Context length (e.g. 131072, 262144)
  --tp <1|2>           Tensor parallelism (1 or 2)
  --devices <list>     Device list for TP=2 (e.g. 0,1)
  --device <idx>       Device index for TP=1 (e.g. 0)
  --model-id <id>      Override /v1/models advertised model ID
  --dflash <dir|none>  DFlash2 draft directory, or "none" to use built-in MTP
  --no-dflash          Shorthand for --dflash none
  --extra "<flags>"        Set QWENGINE_EXTRA_ARGS (pass "" to clear)
  --prewarm-ple <mode>     PLE page-cache prewarm: auto, sync, bg, or off
  --sycl-graph <0|1|auto>  Override QW_SYCL_GRAPH ("auto" unsets it)
  --dry-run, --show    Print the config that would be written without saving
  --start              Start qwengine-b70 after writing config
  --restart            Restart qwengine-b70 after writing config
  -h, --help           Show this help
HELP
}

die() { printf 'configure-variant: %s\n' "$*" >&2; exit 1; }

PROG_NAME="$(basename -- "$0")"
while (( $# )); do
  case "$1" in
    --prog-name)       PROG_NAME="$2"; shift 2 ;;
    --variant)         VARIANT_NAME="$2"; shift 2 ;;
    --model-dir)       MODEL_DIR="$2"; shift 2 ;;
    --model-id)        MODEL_ID="$2"; shift 2 ;;
    --dflash)          DFLASH_DIR="$2"; DFLASH_SET=1; shift 2 ;;
    --no-dflash)       DFLASH_DIR="none"; DFLASH_SET=1; shift ;;
    --host)            OPT_HOST="$2"; shift 2 ;;
    --port)            OPT_PORT="$2"; shift 2 ;;
    --ctx)             OPT_CTX="$2"; shift 2 ;;
    --tp)              OPT_TP="$2"; shift 2 ;;
    --devices)         OPT_DEVICES="$2"; shift 2 ;;
    --device)          OPT_DEVICE="$2"; shift 2 ;;
    --prefill-chunk)   OPT_PREFILL_CHUNK="$2"; shift 2 ;;
    --snapshots)       OPT_SNAPSHOTS="$2"; shift 2 ;;
    --extra)               OPT_EXTRA_ARGS="$2"; OPT_EXTRA_SET=1; shift 2 ;;
    --prewarm-ple)         OPT_PREWARM_PLE="$2"; OPT_PREWARM_PLE_SET=1; shift 2 ;;
    --default-prewarm-ple) DEFAULT_PREWARM_PLE="$2"; shift 2 ;;
    --sycl-graph)          OPT_SYCL_GRAPH="$2"; OPT_SYCL_GRAPH_SET=1; shift 2 ;;
    --dry-run|--show)  DRY_RUN=1; shift ;;
    --start)           ACTION="start"; shift ;;
    --restart)         ACTION="restart"; shift ;;
    -h|--help)         usage "$PROG_NAME"; exit 0 ;;
    *)                 die "Unknown option: $1 (try --help)" ;;
  esac
done

[[ -n "$MODEL_DIR" ]] || die "--model-dir is required"
[[ -d "$MODEL_DIR" ]] || die "Model directory not found: $MODEL_DIR"

REQUIRED=(
  config.json
  generation_config.json
  model.safetensors.index.json
  tokenizer-compat/tokenizer.json
  tokenizer-compat/tokenizer_config.json
  tokenizer-compat/chat_template.jinja
)
missing=()
for f in "${REQUIRED[@]}"; do
  [[ -f "$MODEL_DIR/$f" ]] || missing+=("$f")
done
(( ${#missing[@]} == 0 )) || die "Model directory $MODEL_DIR is missing: ${missing[*]}"

# Load existing saved settings so switching variants preserves user preferences.
CUR_MODELS_ROOT=""
CUR_HOST=""
CUR_PORT=""
CUR_CTX=""
CUR_TP=""
CUR_DEVICES=""
CUR_DEVICE=""
CUR_PREFILL_CHUNK=""
CUR_SNAPSHOTS=""
CUR_EXTRA_ARGS=""
CUR_START_TIMEOUT=""
CUR_PREWARM_PLE=""
CUR_SYCL_GRAPH=""
CUR_DFLASH_DIR=""
CUR_ONEAPI_ROOT=""
CUR_ONEAPI_SETVARS=""

if [[ -r "$CONFIG" ]]; then
  set +u
  # shellcheck source=/dev/null
  source "$CONFIG"
  set -u
  CUR_MODELS_ROOT="${QWENGINE_MODELS_ROOT-}"
  CUR_HOST="${HOST-}"
  CUR_PORT="${PORT-}"
  CUR_CTX="${QWENGINE_CTX-}"
  CUR_TP="${QWENGINE_TP-}"
  CUR_DEVICES="${QWENGINE_DEVICES-}"
  CUR_DEVICE="${QWENGINE_DEVICE-}"
  CUR_PREFILL_CHUNK="${QWENGINE_PREFILL_CHUNK-}"
  CUR_SNAPSHOTS="${QWENGINE_SNAPSHOTS-}"
  CUR_EXTRA_ARGS="${QWENGINE_EXTRA_ARGS-}"
  CUR_START_TIMEOUT="${QWENGINE_START_TIMEOUT-}"
  CUR_PREWARM_PLE="${QWENGINE_PREWARM_PLE-}"
  CUR_SYCL_GRAPH="${QW_SYCL_GRAPH-}"
  CUR_DFLASH_DIR="${QWENGINE_DFLASH_DIR-}"
  CUR_ONEAPI_ROOT="${ONEAPI_ROOT-}"
  CUR_ONEAPI_SETVARS="${ONEAPI_SETVARS-}"
fi

# Resolve final values
FINAL_MODEL_DIR="$MODEL_DIR"
FINAL_MODEL_ID="${MODEL_ID:-qwen4-35b-a3b}"

if (( DFLASH_SET )); then
  FINAL_DFLASH_DIR="$DFLASH_DIR"
elif [[ -n "$CUR_DFLASH_DIR" ]]; then
  FINAL_DFLASH_DIR="$CUR_DFLASH_DIR"
elif [[ -f "$DEFAULT_DFLASH/config.json" ]]; then
  FINAL_DFLASH_DIR="$DEFAULT_DFLASH"
else
  FINAL_DFLASH_DIR="none"
fi

if [[ "$FINAL_DFLASH_DIR" != "none" && -n "$FINAL_DFLASH_DIR" ]]; then
  [[ -f "$FINAL_DFLASH_DIR/config.json" ]] \
    || die "DFlash2 directory missing config.json: $FINAL_DFLASH_DIR (or pass --no-dflash)"
fi

FINAL_HOST="${OPT_HOST:-$CUR_HOST}"
FINAL_PORT="${OPT_PORT:-$CUR_PORT}"
FINAL_CTX="${OPT_CTX:-$CUR_CTX}"
FINAL_TP="${OPT_TP:-$CUR_TP}"
FINAL_DEVICES="${OPT_DEVICES:-$CUR_DEVICES}"
FINAL_DEVICE="${OPT_DEVICE:-$CUR_DEVICE}"
FINAL_PREFILL_CHUNK="${OPT_PREFILL_CHUNK:-$CUR_PREFILL_CHUNK}"
FINAL_SNAPSHOTS="${OPT_SNAPSHOTS:-$CUR_SNAPSHOTS}"
if (( OPT_EXTRA_SET )); then
  FINAL_EXTRA_ARGS="$OPT_EXTRA_ARGS"
else
  FINAL_EXTRA_ARGS="$CUR_EXTRA_ARGS"
fi
if (( OPT_PREWARM_PLE_SET )); then
  case "${OPT_PREWARM_PLE,,}" in
    auto|sync|bg|off|on|0|1) FINAL_PREWARM_PLE="$OPT_PREWARM_PLE" ;;
    *) die "Invalid --prewarm-ple '$OPT_PREWARM_PLE' (expected: auto, sync, bg, or off)" ;;
  esac
elif [[ -n "$DEFAULT_PREWARM_PLE" ]]; then
  FINAL_PREWARM_PLE="$DEFAULT_PREWARM_PLE"
elif [[ -n "$CUR_PREWARM_PLE" ]]; then
  FINAL_PREWARM_PLE="$CUR_PREWARM_PLE"
else
  FINAL_PREWARM_PLE="auto"
fi

if (( OPT_SYCL_GRAPH_SET )); then
  if [[ "$OPT_SYCL_GRAPH" == "auto" ]]; then
    FINAL_SYCL_GRAPH=""
  else
    FINAL_SYCL_GRAPH="$OPT_SYCL_GRAPH"
  fi
else
  FINAL_SYCL_GRAPH="$CUR_SYCL_GRAPH"
fi

render_config() {
  printf '# Generated by %s (%s)\n' "$PROG_NAME" "${VARIANT_NAME:-custom}"
  [[ -z "$CUR_MODELS_ROOT" ]]     || printf 'QWENGINE_MODELS_ROOT=%q\n' "$CUR_MODELS_ROOT"
  printf 'QWENGINE_MODEL_DIR=%q\n' "$FINAL_MODEL_DIR"
  printf 'QWENGINE_MODEL_ID=%q\n' "$FINAL_MODEL_ID"
  printf 'QWENGINE_DFLASH_DIR=%q\n' "$FINAL_DFLASH_DIR"
  [[ -z "$FINAL_HOST" ]]          || printf 'HOST=%q\n' "$FINAL_HOST"
  [[ -z "$FINAL_PORT" ]]          || printf 'PORT=%q\n' "$FINAL_PORT"
  [[ -z "$FINAL_CTX" ]]           || printf 'QWENGINE_CTX=%q\n' "$FINAL_CTX"
  [[ -z "$FINAL_TP" ]]            || printf 'QWENGINE_TP=%q\n' "$FINAL_TP"
  [[ -z "$FINAL_DEVICES" ]]       || printf 'QWENGINE_DEVICES=%q\n' "$FINAL_DEVICES"
  [[ -z "$FINAL_DEVICE" ]]        || printf 'QWENGINE_DEVICE=%q\n' "$FINAL_DEVICE"
  [[ -z "$FINAL_PREFILL_CHUNK" ]] || printf 'QWENGINE_PREFILL_CHUNK=%q\n' "$FINAL_PREFILL_CHUNK"
  [[ -z "$FINAL_SNAPSHOTS" ]]     || printf 'QWENGINE_SNAPSHOTS=%q\n' "$FINAL_SNAPSHOTS"
  [[ -z "$FINAL_EXTRA_ARGS" ]]    || printf 'QWENGINE_EXTRA_ARGS=%q\n' "$FINAL_EXTRA_ARGS"
  [[ -z "$CUR_START_TIMEOUT" ]]   || printf 'QWENGINE_START_TIMEOUT=%q\n' "$CUR_START_TIMEOUT"
  [[ -z "$FINAL_PREWARM_PLE" ]]   || printf 'QWENGINE_PREWARM_PLE=%q\n' "$FINAL_PREWARM_PLE"
  [[ -z "$FINAL_SYCL_GRAPH" ]]    || printf 'QW_SYCL_GRAPH=%q\n' "$FINAL_SYCL_GRAPH"
  [[ -z "$CUR_ONEAPI_ROOT" ]]     || printf 'ONEAPI_ROOT=%q\n' "$CUR_ONEAPI_ROOT"
  [[ -z "$CUR_ONEAPI_SETVARS" ]]  || printf 'ONEAPI_SETVARS=%q\n' "$CUR_ONEAPI_SETVARS"
}

if (( DRY_RUN )); then
  printf '# Dry run (not writing %s)\n' "$CONFIG"
  render_config
  exit 0
fi

mkdir -p "$CONFIG_DIR"
tmp="$(mktemp "$CONFIG_DIR/.env.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
render_config > "$tmp"
mv -f "$tmp" "$CONFIG"
trap - EXIT

printf 'Configured qwengine-b70 -> %s\n' "${VARIANT_NAME:-$FINAL_MODEL_ID}"
printf '  Config:  %s\n' "$CONFIG"
printf '  Model:   %s\n' "$FINAL_MODEL_DIR"
printf '  ID:      %s\n' "$FINAL_MODEL_ID"
printf '  DFlash2: %s\n' "$FINAL_DFLASH_DIR"
printf '  PLE:     prewarm=%s\n' "$FINAL_PREWARM_PLE"
printf '  Bind:    %s:%s (ctx=%s, tp=%s)\n' \
  "${FINAL_HOST:-127.0.0.1 (default)}" \
  "${FINAL_PORT:-8002 (default)}" \
  "${FINAL_CTX:-131072 (default)}" \
  "${FINAL_TP:-auto}"

if [[ -n "$ACTION" ]]; then
  exec "$QWENGINE" "$ACTION"
else
  printf 'Next: run "qwengine-b70 start" (or "qwengine-b70 restart" if already running).\n'
fi
