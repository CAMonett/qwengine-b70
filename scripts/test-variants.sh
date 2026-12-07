#!/usr/bin/env bash
# End-to-end smoke & speed comparison test for Qwen4-35B-A3B NVFP4 variants on qwengine-b70.
# Runs via qwengine-b70 server mode (with post-load PLE prewarm + mincore RAM residency check)
# or direct CLI mode, printing a clean side-by-side summary table.
set -euo pipefail

SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
ROOT="$(cd -- "$(dirname -- "$SELF")/.." && pwd -P)"
QWENGINE="$ROOT/scripts/qwengine"
PREWARM_PY="$ROOT/scripts/prewarm-ple.py"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"

MODELS_ROOT="${QWENGINE_MODELS_ROOT:-}"
if [[ -z "$MODELS_ROOT" && -r "$CONFIG" ]]; then
  MODELS_ROOT="$(bash -c 'source "$1" >/dev/null 2>&1 || true; printf "%s" "${QWENGINE_MODELS_ROOT:-}"' _ "$CONFIG")"
fi
MODELS_ROOT="${MODELS_ROOT:-$HOME/models/qwengine}"

VARIANT="both"
MODE="server"
PROMPT="tell me about the Intel Battlemage architecture as you know it"
HOST="127.0.0.1"
PORT="8019"
CTX="${QWENGINE_CTX:-131072}"
TP="${QWENGINE_TP:-}"
MAX_TOKENS="1024"
SEED="42"
THINKING=0
THINKING_BUDGET="256"
PREWARM_PLE="sync"
USE_DFLASH=1
SHOW_OUTPUT=0
DRY_RUN=0
OUT_DIR=""

usage() {
  cat <<'HELP'
Usage: qwengine-b70-test-variants [options]

End-to-end verification and speed test for installed Qwen4-35B-A3B NVFP4 variants.

Options:
  --variant <name>        Variant(s) to test: both (default: stock+abliterated), stock, abliterated, fp8, or all
  --mode <server|cli>     server (default, uses qwengine-b70 start + post-load PLE prewarm)
                          or cli (one-shot ./build-bmg/apps/qwengine)
  --prompt "<text>"       Prompt to run on each variant
                          (default: "tell me about the Intel Battlemage architecture as you know it")
  --max-tokens <N>        Max output tokens (default: 1024)
  --seed <N>              Sampling seed (default: 42)
  --thinking              Enable reasoning/thinking output (default: disabled for clean timing)
  --thinking-budget <N>   Thinking token budget in CLI mode when --thinking is set (default: 256)
  --prewarm-ple <mode>    PLE prewarm mode: sync (default), bg, auto, or off
  --ctx <tokens>          Context length (default: $QWENGINE_CTX or 131072)
  --tp <1|2>              Tensor parallelism (default: auto)
  --no-dflash             Disable DFlash2 drafter (use built-in MTP)
  --host <ip>             Temporary server bind host in server mode (default: 127.0.0.1)
  --port <port>           Temporary server port in server mode (default: 8019)
  --models-dir <dir>      Base folder for checkpoints (default: $QWENGINE_MODELS_ROOT or ~/models/qwengine)
  --show-output           Print full model response text for each variant
  --save-dir <dir>        Save raw responses/logs into <dir>
  --dry-run               Print test plan without starting the server or using GPUs
  -h, --help              Show this help
HELP
}

die() { printf 'test-variants: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

while (( $# )); do
  case "$1" in
    --variant)         VARIANT="$2"; shift 2 ;;
    --mode)            MODE="$2"; shift 2 ;;
    --prompt)          PROMPT="$2"; shift 2 ;;
    --max-tokens)      MAX_TOKENS="$2"; shift 2 ;;
    --seed)            SEED="$2"; shift 2 ;;
    --thinking)        THINKING=1; shift ;;
    --no-thinking)     THINKING=0; shift ;;
    --thinking-budget) THINKING_BUDGET="$2"; shift 2 ;;
    --prewarm-ple)     PREWARM_PLE="$2"; shift 2 ;;
    --ctx)             CTX="$2"; shift 2 ;;
    --tp)              TP="$2"; shift 2 ;;
    --no-dflash)       USE_DFLASH=0; shift ;;
    --host)            HOST="$2"; shift 2 ;;
    --port)            PORT="$2"; shift 2 ;;
    --models-dir)      MODELS_ROOT="$2"; shift 2 ;;
    --show-output)     SHOW_OUTPUT=1; shift ;;
    --save-dir)        OUT_DIR="$2"; shift 2 ;;
    --dry-run)         DRY_RUN=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)                 die "Unknown option: $1 (try --help)" ;;
  esac
done

case "$VARIANT" in
  both|all|stock|abliterated|fp8) ;;
  *) die "Invalid --variant '$VARIANT' (expected: both, all, stock, abliterated, or fp8)" ;;
esac
case "$MODE" in
  server|cli) ;;
  *) die "Invalid --mode '$MODE' (expected: server or cli)" ;;
esac

DFLASH_DIR="none"
if (( USE_DFLASH )) && [[ -f "$MODELS_ROOT/qwen4-35b-a3b-dflash2/config.json" ]]; then
  DFLASH_DIR="$MODELS_ROOT/qwen4-35b-a3b-dflash2"
fi

resolve_fp8_dir() {
  local cand
  for cand in \
    "$MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated" \
    "$MODELS_ROOT/Qwen4-35B-A3B-FP8-Abliterated" \
    "$HOME/models/models/Qwen4-35B-A3B-FP8-Abliterated" \
    "$MODELS_ROOT/qwen4-35b-a3b-fp8" \
    "$MODELS_ROOT/Qwen4-35B-A3B-FP8" \
    "$HOME/models/models/Qwen4-35B-A3B-FP8"; do
    if [[ -f "$cand/config.json" ]]; then
      printf '%s' "$cand"
      return 0
    fi
  done
  printf '%s' "$MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated"
}

TARGETS=()
if [[ "$VARIANT" == "both" || "$VARIANT" == "all" ]]; then
  [[ -f "$MODELS_ROOT/qwen4-35b-a3b-nvfp4/config.json" ]] && TARGETS+=(stock)
  [[ -f "$MODELS_ROOT/qwen4-35b-a3b-nvfp4-abliterated/config.json" ]] && TARGETS+=(abliterated)
  if [[ "$VARIANT" == "all" ]]; then
    fp8_cand="$(resolve_fp8_dir)"
    [[ -f "$fp8_cand/config.json" ]] && TARGETS+=(fp8)
  fi
  (( ${#TARGETS[@]} > 0 )) || die "No Qwen4 variants found under $MODELS_ROOT"
else
  TARGETS+=("$VARIANT")
fi

variant_dir() {
  case "$1" in
    stock)       printf '%s' "$MODELS_ROOT/qwen4-35b-a3b-nvfp4" ;;
    abliterated) printf '%s' "$MODELS_ROOT/qwen4-35b-a3b-nvfp4-abliterated" ;;
    fp8)         resolve_fp8_dir ;;
  esac
}

variant_id() {
  case "$1" in
    stock)       printf 'qwen4-35b-a3b' ;;
    abliterated) printf 'qwen4-35b-a3b-abliterated' ;;
    fp8)         printf 'qwen4-35b-a3b-fp8-abliterated' ;;
  esac
}

for v in "${TARGETS[@]}"; do
  vdir="$(variant_dir "$v")"
  [[ -f "$vdir/config.json" ]] || die "Variant '$v' not found at $vdir"
done

display_path() {
  local p="$1"
  if [[ -n "${HOME:-}" && "$HOME" != "/" ]]; then
    local h="${HOME%/}"
    if [[ "$p" == "$h" ]]; then
      printf '~'
      return
    elif [[ "$p" == "$h/"* ]]; then
      printf '~/%s' "${p#"$h/"}"
      return
    fi
  fi
  printf '%s' "$p"
}

if (( DRY_RUN )); then
  say "=== qwengine-b70 Variant Test Plan (dry-run) ==="
  say "Mode:        $MODE"
  say "Variants:    ${TARGETS[*]}"
  say "Models root: $(display_path "$MODELS_ROOT")"
  say "DFlash2:     $(display_path "$DFLASH_DIR")"
  say "Context:     $CTX (tp=${TP:-auto}, prewarm_ple=$PREWARM_PLE)"
  say "Prompt:      $PROMPT"
  say "Options:     max_tokens=$MAX_TOKENS seed=$SEED thinking=$THINKING"
  [[ "$MODE" == "server" ]] && say "Endpoint:    http://$HOST:$PORT/v1"
  exit 0
fi

# Refuse to collide with an already-running qwengine-b70 server.
if "$QWENGINE" status >/dev/null 2>&1; then
  die "qwengine-b70 is currently running. Stop it first (qwengine-b70 stop) before running this GPU test."
fi

TMP_DIR=""
if [[ -n "$OUT_DIR" ]]; then
  mkdir -p "$OUT_DIR"
  WORK_DIR="$OUT_DIR"
else
  TMP_DIR="$(mktemp -d)"
  WORK_DIR="$TMP_DIR"
fi

cleanup() {
  if [[ "$MODE" == "server" ]]; then
    QWENGINE_UNIT="qwengine-b70-test" HOST="$HOST" PORT="$PORT" "$QWENGINE" stop >/dev/null 2>&1 || true
  fi
  if [[ -n "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

ple_residency_pct() {
  local model_dir="$1"
  python3 - "$model_dir" <<'PY'
import ctypes, json, os, struct, sys
from collections import defaultdict
from pathlib import Path

model_dir = Path(sys.argv[1]).resolve()
idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
by_shard = defaultdict(list)
for k, v in idx.get("weight_map", {}).items():
    if k.startswith(prefix) and k.endswith(".weight"):
        by_shard[v].append(k)

libc = ctypes.CDLL("libc.so.6")
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
pg = os.sysconf("SC_PAGE_SIZE")

total_pages = 0
res_pages = 0
for shard_name, tnames in sorted(by_shard.items()):
    p = model_dir / shard_name
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
    lo = min(base + int(hdr[t]["data_offsets"][0]) for t in tnames)
    hi = max(base + int(hdr[t]["data_offsets"][1]) for t in tnames)
    aligned_lo = (lo // pg) * pg
    span = hi - aligned_lo
    npg = (span + pg - 1) // pg
    fd = os.open(str(p), os.O_RDONLY)
    addr = libc.mmap(None, span, 1, 2, fd, aligned_lo)
    vec = (ctypes.c_ubyte * npg)()
    libc.mincore(addr, span, vec)
    res_pages += sum(b & 1 for b in vec)
    total_pages += npg
    libc.munmap(addr, span)
    os.close(fd)

pct = (100.0 * res_pages / total_pages) if total_pages else 0.0
print(f"{pct:.1f}%")
PY
}

RESULTS=()

run_server_variant() {
  local name="$1" mdir="$2" mid="$3"
  say ""
  say "=== Testing [$name] via qwengine-b70 server ($mdir) ==="
  local t_start=$SECONDS
  local env_cmd=(
    env
    QWENGINE_UNIT="qwengine-b70-test"
    QWENGINE_MODEL_DIR="$mdir"
    QWENGINE_MODEL_ID="$mid"
    QWENGINE_DFLASH_DIR="$DFLASH_DIR"
    QWENGINE_PREWARM_PLE="$PREWARM_PLE"
    QWENGINE_CTX="$CTX"
    HOST="$HOST"
    PORT="$PORT"
  )
  [[ -n "$TP" ]] && env_cmd+=(QWENGINE_TP="$TP")

  "${env_cmd[@]}" "$QWENGINE" start
  local ready_s=$(( SECONDS - t_start ))
  local ple_pct
  ple_pct="$(ple_residency_pct "$mdir")"

  local resp_file="$WORK_DIR/${name}_response.json"
  local metrics
  metrics="$(python3 - "$HOST" "$PORT" "$mid" "$PROMPT" "$MAX_TOKENS" "$SEED" "$THINKING" "$resp_file" <<'PY'
import json, sys, time, urllib.request

host, port, mid, prompt, max_tok, seed, thinking, out_path = sys.argv[1:]
payload = {
    "model": mid,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": int(max_tok),
    "seed": int(seed),
    "chat_template_kwargs": {"enable_thinking": bool(int(thinking))},
}
req = urllib.request.Request(
    f"http://{host}:{port}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
t0 = time.monotonic()
with urllib.request.urlopen(req, timeout=300) as resp:
    raw = resp.read()
dt = max(time.monotonic() - t0, 1e-6)
with open(out_path, "wb") as f:
    f.write(raw)
data = json.loads(raw)
usage = data.get("usage", {})
comp = int(usage.get("completion_tokens", 0))
reas = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
tps = comp / dt
print(f"{comp}|{reas}|{dt:.2f}|{tps:.1f}")
PY
)"

  IFS='|' read -r comp reas dt tps <<< "$metrics"
  say "Result [$name]: ${comp} tokens (${reas} reasoning) in ${dt}s -> ${tps} tok/s (PLE in RAM: ${ple_pct}, startup+prewarm: ${ready_s}s)"

  if (( SHOW_OUTPUT )); then
    say "--- [$name] Response ---"
    python3 - "$resp_file" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d["choices"][0]["message"].get("content", ""))
PY
  fi

  QWENGINE_UNIT="qwengine-b70-test" HOST="$HOST" PORT="$PORT" "$QWENGINE" stop
  RESULTS+=("$name|$ready_s s|$ple_pct|$comp|$dt s|$tps tok/s")
}

run_cli_variant() {
  local name="$1" mdir="$2"
  local bin="$ROOT/build-bmg/apps/qwengine"
  [[ -x "$bin" ]] || die "Binary not built: $bin (run: bash setup.sh --build)"

  say ""
  say "=== Testing [$name] via direct CLI ($mdir) ==="
  if [[ "$PREWARM_PLE" == "sync" || "$PREWARM_PLE" == "on" || "$PREWARM_PLE" == "1" ]]; then
    python3 "$PREWARM_PY" "$mdir"
  fi

  local setvars="${ONEAPI_SETVARS:-${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh}"
  if [[ -r "$setvars" ]]; then
    set +euo pipefail
    # shellcheck source=/dev/null
    source "$setvars" --force >/dev/null 2>&1 || true
    set -euo pipefail
  fi
  export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}"

  local args=(
    --model-dir "$mdir"
    --ctx "$CTX" --prefill-chunk 4096 --kv k8v8 --dense fp8 --snapshots 4
    --max-new "$MAX_TOKENS" --seed "$SEED" --stats
    --prompt "$PROMPT"
  )
  if [[ -n "$TP" ]]; then
    args+=(--tp "$TP")
  else
    args+=(--tp 2 --devices 0,1)
  fi
  if [[ "$DFLASH_DIR" != "none" ]]; then
    args+=(--dflash-dir "$DFLASH_DIR" --spec dflash)
  else
    args+=(--spec auto)
  fi
  if (( THINKING )); then
    args+=(--thinking-budget "$THINKING_BUDGET")
  else
    args+=(--no-thinking)
  fi

  local out_f="$WORK_DIR/${name}_cli.out"
  local err_f="$WORK_DIR/${name}_cli.err"
  local t_start=$SECONDS
  (cd "$ROOT" && "$bin" "${args[@]}") > "$out_f" 2> "$err_f"
  local total_s=$(( SECONDS - t_start ))
  local ple_pct
  ple_pct="$(ple_residency_pct "$mdir")"

  local comp tps dt
  comp="$(awk '/^generated tokens/{print $3}' "$err_f" | tail -n 1)"
  dt="$(awk '/^decode[[:space:]]/{print $2}' "$err_f" | tail -n 1)"
  tps="$(awk '/^decode speed/{print $3}' "$err_f" | tail -n 1)"
  say "Result [$name]: ${comp:-?} tokens in ${dt:-?}s -> ${tps:-?} tok/s (PLE in RAM: ${ple_pct}, wall: ${total_s}s)"

  if (( SHOW_OUTPUT )); then
    say "--- [$name] Response ---"
    grep -v '^\[20[0-9][0-9]-' "$out_f" || true
  fi

  RESULTS+=("$name|${total_s}s|$ple_pct|${comp:-?}|${dt:-?}s|${tps:-?} tok/s")
}

for v in "${TARGETS[@]}"; do
  vdir="$(variant_dir "$v")"
  vid="$(variant_id "$v")"
  if [[ "$MODE" == "server" ]]; then
    run_server_variant "$v" "$vdir" "$vid"
  else
    run_cli_variant "$v" "$vdir"
  fi
done

say ""
say "=== Summary ==="
printf '%-14s %-12s %-10s %-10s %-10s %-12s\n' "Variant" "Startup" "PLE RAM" "Tokens" "Decode" "Speed"
printf '%-14s %-12s %-10s %-10s %-10s %-12s\n' "-------" "-------" "-------" "------" "------" "-----"
for row in "${RESULTS[@]}"; do
  IFS='|' read -r c1 c2 c3 c4 c5 c6 <<< "$row"
  printf '%-14s %-12s %-10s %-10s %-10s %-12s\n' "$c1" "$c2" "$c3" "$c4" "$c5" "$c6"
done
