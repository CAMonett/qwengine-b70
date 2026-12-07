#!/usr/bin/env bash
# Turnkey Intel Arc Pro B70 / Battlemage (intel_gpu_bmg_g31) bring-up installer for qwengine-b70.
# Checks Intel GPUs & oneAPI/SYCL toolchain, builds build-bmg/, optionally pulls Qwen4 + DFlash2
# checkpoints, installs CLI symlinks, and configures ~/.config/qwengine-b70/env.
set -euo pipefail

SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
ROOT="$(cd -- "$(dirname -- "$SELF")/.." && pwd -P)"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"
ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-$ONEAPI_ROOT/setvars.sh}"
TOOLS_VENV="$ROOT/.tools/venv"

VARIANT="stock"
PULL_DFLASH=1
DO_BUILD=1
DO_TEST=0
DO_DOWNLOAD=1
FORCE_DOWNLOAD=0
OFFLINE=0
DO_INSTALL_CMD=1
DO_CONFIGURE=1
DO_START=0
CHECK_ONLY=0
USE_JIT=0

OPT_MODELS_ROOT="${QWENGINE_MODELS_ROOT:-}"
OPT_HOST=""
OPT_PORT=""
OPT_CTX=""
OPT_TP=""

usage() {
  cat <<'HELP'
Usage: bash scripts/install.sh [options]

Turnkey bring-up for qwengine-b70 on Intel Arc Pro B70 / Battlemage (SYCL Level Zero V2).

Options:
  --check, --preflight    Inspect Intel GPUs, oneAPI toolchain, ocloc, Python/HF, and models; change nothing
  --variant <name>        Model variant to pull & configure: stock (default), abliterated, fp8, both, or all
  --no-dflash             Skip pulling/enabling the companion DFlash2 drafter (use built-in MTP)
  --models-dir <dir>      Base folder for Qwen4 checkpoints (default: $QWENGINE_MODELS_ROOT or ~/models/qwengine)
  --build-only            Check toolchain, build, and install CLI commands (skip model download)
  --skip-build            Skip CMake/Ninja build (use existing build-bmg/)
  --skip-download         Skip Hugging Face model downloads
  --force-download        Force online HF verification/pull even when models exist locally
  --offline               Never access the network (fail if any requested model is missing)
  --test                  Run the 6-suite GPU ctest suite after building
  --jit                   Build SYCL JIT instead of intel_gpu_bmg_g31 AOT (if ocloc is unavailable)
  --host <ip>             Save HOST in ~/.config/qwengine-b70/env (default: 127.0.0.1)
  --port <port>           Save PORT in ~/.config/qwengine-b70/env (default: 8002)
  --ctx <tokens>          Save QWENGINE_CTX in ~/.config/qwengine-b70/env (default: 131072)
  --tp <1|2>              Save QWENGINE_TP (default: auto 2 if >=2 Intel GPUs, else 1)
  --start                 Start qwengine-b70 after installation finishes
  -h, --help              Show this help

Environment directives:
  ONEAPI_ROOT             Intel oneAPI install prefix (default: /opt/intel/oneapi)
  ONEAPI_SETVARS          Path to Intel oneAPI setvars.sh (default: $ONEAPI_ROOT/setvars.sh)
  OCLOC_ROOT              Optional directory containing bin/ocloc & lib/
  QWENGINE_MODELS_ROOT    Base folder for Qwen4 checkpoints (default: ~/models/qwengine)
  QWENGINE_CONFIG         Config env path (default: ~/.config/qwengine-b70/env)
  BIN_DIR                 CLI symlink directory (default: ~/.local/bin)
  HF_TOKEN                Optional Hugging Face token
HELP
}

say()  { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

while (( $# )); do
  case "$1" in
    --check|--preflight) CHECK_ONLY=1; shift ;;
    --variant)           VARIANT="$2"; shift 2 ;;
    --no-dflash)         PULL_DFLASH=0; shift ;;
    --models-dir)        OPT_MODELS_ROOT="$2"; shift 2 ;;
    --build-only)        DO_DOWNLOAD=0; shift ;;
    --skip-build)        DO_BUILD=0; shift ;;
    --skip-download)     DO_DOWNLOAD=0; shift ;;
    --force-download)    FORCE_DOWNLOAD=1; shift ;;
    --offline)           OFFLINE=1; shift ;;
    --test)              DO_TEST=1; shift ;;
    --jit)               USE_JIT=1; shift ;;
    --host)              OPT_HOST="$2"; shift 2 ;;
    --port)              OPT_PORT="$2"; shift 2 ;;
    --ctx)               OPT_CTX="$2"; shift 2 ;;
    --tp)                OPT_TP="$2"; shift 2 ;;
    --start)             DO_START=1; shift ;;
    -h|--help)           usage; exit 0 ;;
    *)                   die "Unknown option: $1 (try --help)" ;;
  esac
done

case "$VARIANT" in
  stock|abliterated|fp8|both|all) ;;
  *) die "Invalid --variant '$VARIANT' (expected: stock, abliterated, fp8, both, or all)" ;;
esac

MODELS_ROOT="${OPT_MODELS_ROOT:-$HOME/models/qwengine}"
export QWENGINE_MODELS_ROOT="$MODELS_ROOT"
export ONEAPI_ROOT ONEAPI_SETVARS

load_oneapi() {
  local _saved_bin_dir="${BIN_DIR-__UNSET__}"
  if [[ -r "$ONEAPI_SETVARS" ]]; then
    set +euo pipefail
    # shellcheck source=/dev/null
    source "$ONEAPI_SETVARS" --force >/dev/null 2>&1 || true
    set -euo pipefail
  fi
  if [[ "$_saved_bin_dir" == "__UNSET__" ]]; then
    unset BIN_DIR || true
  else
    export BIN_DIR="$_saved_bin_dir"
  fi
  local ocloc_root="${OCLOC_ROOT:-}"
  if [[ -z "$ocloc_root" ]] && ! command -v ocloc >/dev/null 2>&1; then
    if [[ -x "$HOME/.local/share/strata/tools/ocloc/bin/ocloc" ]]; then
      ocloc_root="$HOME/.local/share/strata/tools/ocloc"
    fi
  fi
  if [[ -n "$ocloc_root" ]]; then
    [[ -d "$ocloc_root/bin" ]] && export PATH="$ocloc_root/bin:$PATH"
    [[ -d "$ocloc_root/lib" ]] && export LD_LIBRARY_PATH="$ocloc_root/lib:${LD_LIBRARY_PATH:-}"
  fi
  export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}"
}

count_intel_drm_gpus() {
  local n=0 card
  for card in /sys/class/drm/card[0-9]; do
    [[ -r "$card/device/vendor" ]] || continue
    if [[ "$(<"$card/device/vendor")" == "0x8086" ]]; then
      (( n += 1 ))
    fi
  done
  printf '%d' "$n"
}

find_hf_python() {
  if [[ -n "${HF_PULL_PYTHON:-}" ]] && "$HF_PULL_PYTHON" -c "import huggingface_hub" >/dev/null 2>&1; then
    printf '%s' "$HF_PULL_PYTHON"
    return 0
  fi
  local cand
  for cand in \
    "$(command -v python3 2>/dev/null || true)" \
    "$TOOLS_VENV/bin/python" \
    "${VIRTUAL_ENV:-}/bin/python" \
    "$HOME/.venv/bin/python" \
    "$HOME/venv/bin/python" \
    "$HOME"/*/.venv/bin/python \
    "$HOME"/*/venv/bin/python; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    if "$cand" -c "import huggingface_hub" >/dev/null 2>&1; then
      printf '%s' "$cand"
      return 0
    fi
  done
  return 1
}

ensure_hf_python() {
  local py
  if py="$(find_hf_python)"; then
    export HF_PULL_PYTHON="$py"
    return 0
  fi
  say "Bootstrapping lightweight Python venv in $TOOLS_VENV for huggingface_hub + hf_xet..."
  mkdir -p "$ROOT/.tools"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$TOOLS_VENV"
    uv pip install --python "$TOOLS_VENV/bin/python" huggingface_hub hf_xet
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m venv "$TOOLS_VENV"
    "$TOOLS_VENV/bin/pip" install --upgrade pip huggingface_hub hf_xet
  else
    die "python3 is required to install huggingface_hub (or set HF_PULL_PYTHON)."
  fi
  export HF_PULL_PYTHON="$TOOLS_VENV/bin/python"
}

preflight() {
  local ok=1
  [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
    || die "qwengine-b70 requires Linux x86_64."

  load_oneapi

  say "=== qwengine-b70 Preflight (Intel Arc Pro B70 / Battlemage) ==="

  local gpu_count
  gpu_count="$(count_intel_drm_gpus)"
  if (( gpu_count > 0 )); then
    say "Intel DRM GPUs:   $gpu_count detected (default TP=$(( gpu_count >= 2 ? 2 : 1 )))"
  else
    warn "No Intel DRM GPUs (vendor 0x8086) detected under /sys/class/drm/."
    ok=0
  fi

  local sycl_ls_bin=""
  if command -v sycl-ls >/dev/null 2>&1; then
    sycl_ls_bin="$(command -v sycl-ls)"
  elif [[ -x "$ONEAPI_ROOT/compiler/latest/bin/sycl-ls" ]]; then
    sycl_ls_bin="$ONEAPI_ROOT/compiler/latest/bin/sycl-ls"
  fi

  if [[ -n "$sycl_ls_bin" ]]; then
    local lz_devs
    lz_devs="$("$sycl_ls_bin" 2>/dev/null | grep '^\[level_zero:gpu\]' || true)"
    if [[ -n "$lz_devs" ]]; then
      while IFS= read -r line; do
        say "Level Zero GPU:   $line"
      done <<< "$lz_devs"
    else
      warn "sycl-ls found no [level_zero:gpu] devices. Check Intel GPU driver & Level Zero runtime."
      ok=0
    fi
  else
    warn "sycl-ls not found (check ONEAPI_ROOT=$ONEAPI_ROOT)."
    ok=0
  fi

  local tool
  for tool in icpx cmake ninja; do
    if command -v "$tool" >/dev/null 2>&1; then
      say "Tool ($tool):      $(command -v "$tool")"
    else
      warn "Missing required tool: $tool"
      ok=0
    fi
  done

  if (( USE_JIT )); then
    say "SYCL target:      JIT (--jit; ocloc not required)"
  elif command -v ocloc >/dev/null 2>&1; then
    say "Tool (ocloc):     $(command -v ocloc) (AOT target: ${QWENGINE_SYCL_AOT:-intel_gpu_bmg_g31})"
  else
    warn "Missing ocloc (required for intel_gpu_bmg_g31 AOT). Install intel-ocloc, set OCLOC_ROOT, or pass --jit."
    ok=0
  fi

  local hf_py=""
  if hf_py="$(find_hf_python)"; then
    say "Python HF hub:    $hf_py"
  else
    say "Python HF hub:    not installed yet (install.sh can bootstrap $TOOLS_VENV)"
  fi

  say "Models root:      $MODELS_ROOT"
  local vdir
  for vdir in qwen4-35b-a3b-nvfp4 qwen4-35b-a3b-nvfp4-abliterated qwen4-35b-a3b-fp8-abliterated qwen4-35b-a3b-dflash2; do
    if [[ -f "$MODELS_ROOT/$vdir/config.json" ]]; then
      say "  [present]       $MODELS_ROOT/$vdir"
    elif [[ "$vdir" == "qwen4-35b-a3b-fp8-abliterated" && -f "$HOME/models/models/Qwen4-35B-A3B-FP8-Abliterated/config.json" ]]; then
      say "  [present]       $HOME/models/models/Qwen4-35B-A3B-FP8-Abliterated"
    else
      say "  [not pulled]    $MODELS_ROOT/$vdir"
    fi
  done

  if [[ -x "$ROOT/build-bmg/apps/qwengine-serve" ]]; then
    say "Build:            $ROOT/build-bmg/apps/qwengine-serve (ready)"
  else
    say "Build:            not built yet"
  fi

  if (( ! ok )); then
    say ""
    say "Required Intel prerequisites for B70 / Battlemage:"
    say "  - Linux Intel Xe / Battlemage GPU driver + Level Zero runtime"
    say "  - Intel oneAPI Base Toolkit (icpx + oneMKL SYCL): https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html"
    say "  - ocloc (intel-ocloc) for AOT builds, or pass --jit"
    say "  - CMake >= 3.28 and Ninja"
    return 1
  fi
  return 0
}

if (( CHECK_ONLY )); then
  preflight
  exit $?
fi

preflight || die "Preflight failed; install the missing prerequisites above and rerun."

if (( DO_BUILD )); then
  say ""
  say "==> Building qwengine-b70..."
  if (( USE_JIT )); then
    QWENGINE_SYCL_AOT="" bash "$ROOT/setup.sh" --build
  else
    bash "$ROOT/setup.sh" --build
  fi
fi

if (( DO_TEST )); then
  say ""
  say "==> Running GPU test suite..."
  bash "$ROOT/setup.sh" --test
fi

if (( DO_INSTALL_CMD )); then
  say ""
  say "==> Installing CLI commands..."
  bash "$ROOT/setup.sh" --install-cmd
fi

if (( DO_DOWNLOAD )); then
  say ""
  dl_args=(--models-dir "$MODELS_ROOT" --variant "$VARIANT")
  (( PULL_DFLASH )) || dl_args+=(--no-dflash)

  need_download=1
  if (( ! FORCE_DOWNLOAD )); then
    say "==> Checking local Qwen4 checkpoint(s) (offline)..."
    if python3 "$ROOT/scripts/download_model.py" --check-local "${dl_args[@]}"; then
      say "All requested checkpoints are already complete locally; skipping online download."
      need_download=0
    fi
  fi

  if (( need_download )); then
    if (( OFFLINE )); then
      die "Offline mode (--offline): required checkpoint(s) are missing locally. Place them under $MODELS_ROOT or rerun without --offline."
    fi
    say "==> Pulling missing Qwen4 checkpoint(s) into $MODELS_ROOT..."
    ensure_hf_python
    (( FORCE_DOWNLOAD )) && dl_args+=(--force)
    "$ROOT/scripts/download_model.py" "${dl_args[@]}"
  fi
fi

if (( DO_CONFIGURE )); then
  say ""
  say "==> Configuring $CONFIG..."
  cfg_script="$ROOT/scripts/use-qwen4-stock.sh"
  cfg_model_dir="$MODELS_ROOT/qwen4-35b-a3b-nvfp4"
  if [[ "$VARIANT" == "abliterated" ]]; then
    cfg_script="$ROOT/scripts/use-qwen4-abliterated.sh"
    cfg_model_dir="$MODELS_ROOT/qwen4-35b-a3b-nvfp4-abliterated"
  elif [[ "$VARIANT" == "fp8" ]]; then
    cfg_script="$ROOT/scripts/use-qwen4-fp8.sh"
    cfg_model_dir="$MODELS_ROOT/qwen4-35b-a3b-fp8-abliterated"
    if [[ ! -f "$cfg_model_dir/config.json" && -f "$HOME/models/models/Qwen4-35B-A3B-FP8-Abliterated/config.json" ]]; then
      cfg_model_dir="$HOME/models/models/Qwen4-35B-A3B-FP8-Abliterated"
    fi
  fi

  if [[ -f "$cfg_model_dir/config.json" ]]; then
    cfg_args=()
    [[ -n "$OPT_HOST" ]] && cfg_args+=(--host "$OPT_HOST")
    [[ -n "$OPT_PORT" ]] && cfg_args+=(--port "$OPT_PORT")
    [[ -n "$OPT_CTX" ]]  && cfg_args+=(--ctx "$OPT_CTX")
    [[ -n "$OPT_TP" ]]   && cfg_args+=(--tp "$OPT_TP")
    (( PULL_DFLASH )) || cfg_args+=(--no-dflash)
    QWENGINE_MODELS_ROOT="$MODELS_ROOT" "$cfg_script" "${cfg_args[@]}"
  else
    say "Skipped variant config because checkpoint is not downloaded yet ($cfg_model_dir)."
    say "After pulling a model with hf-pull, run: qwengine-b70-use-stock (or qwengine-b70-use-abliterated)."
  fi
fi

say ""
say "=== Intel Arc Pro B70 bring-up complete ==="
if (( DO_START )); then
  exec "$ROOT/scripts/qwengine" start
else
  say "Start the server:   qwengine-b70 start   (or: qwengine-b70 serve)"
  say "Check status:       qwengine-b70 status"
  say "Switch variants:    qwengine-b70-use-stock | qwengine-b70-use-abliterated | qwengine-b70-use-fp8"
  say "Pull any HF repo:   hf-pull <owner/repo> [--qwengine]"
fi
