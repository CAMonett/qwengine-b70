#!/usr/bin/env bash
# Intel Arc Pro B70 (intel_gpu_bmg_g31) setup, build, test, benchmark, and server helper.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
BUILD_DIR="${QWENGINE_BUILD_DIR:-$ROOT/build-bmg}"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"

# Load user config if present so --bench/--build honor saved directives (env overrides config).
if [[ -r "$CONFIG" ]]; then
  _env_models_root="${QWENGINE_MODELS_ROOT-}"
  _env_model_dir="${QWENGINE_MODEL_DIR-}"
  _env_dflash_dir="${QWENGINE_DFLASH_DIR-}"
  _env_oneapi_root="${ONEAPI_ROOT-}"
  _env_oneapi_setvars="${ONEAPI_SETVARS-}"
  _env_ocloc_root="${OCLOC_ROOT-}"
  set +u
  # shellcheck source=/dev/null
  source "$CONFIG"
  set -u
  [[ -n "$_env_models_root" ]]    && QWENGINE_MODELS_ROOT="$_env_models_root"
  [[ -n "$_env_model_dir" ]]      && QWENGINE_MODEL_DIR="$_env_model_dir"
  [[ -n "$_env_dflash_dir" ]]     && QWENGINE_DFLASH_DIR="$_env_dflash_dir"
  [[ -n "$_env_oneapi_root" ]]    && ONEAPI_ROOT="$_env_oneapi_root"
  [[ -n "$_env_oneapi_setvars" ]] && ONEAPI_SETVARS="$_env_oneapi_setvars"
  [[ -n "$_env_ocloc_root" ]]     && OCLOC_ROOT="$_env_ocloc_root"
fi

MODELS_ROOT="${QWENGINE_MODELS_ROOT:-$HOME/models/qwengine}"
DEFAULT_MODEL_DIR="${QWENGINE_MODEL_DIR:-$MODELS_ROOT/qwen4-35b-a3b-nvfp4}"
DEFAULT_DFLASH_DIR="${QWENGINE_DFLASH_DIR:-$MODELS_ROOT/qwen4-35b-a3b-dflash2}"
ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-$ONEAPI_ROOT/setvars.sh}"
SYCL_AOT_TARGET="${QWENGINE_SYCL_AOT:-intel_gpu_bmg_g31}"

usage() {
  cat <<'HELP'
Usage: bash setup.sh [--install | --check | --build | --test | --bench | --serve | --install-cmd | --help]

Intel Arc Pro B70 (intel_gpu_bmg_g31) SYCL / Level Zero setup & helper for qwengine-b70:
  --install      Run full turnkey B70 bring-up (preflight, build, pull model, install CLI, configure)
  --check        Run read-only B70 hardware, oneAPI, ocloc, and model preflight check
  --build        Configure & build build-bmg/ with Intel oneAPI icpx + ocloc AOT
  --test         Run all 6 GPU unit test suites via ctest
  --bench        Run dual-B70 qwengine-bench (pp512+tg128, TP=2, DFlash2 if present)
  --serve        Start the OpenAI-compatible server in the foreground
  --install-cmd  Install CLI symlinks in ${BIN_DIR:-~/.local/bin}:
                   qwengine-b70, hf-pull, qwengine-b70-use-stock, qwengine-b70-use-abliterated,
                   qwengine-b70-test-variants
  (no args)      Open interactive menu

Configuration directives (environment or ~/.config/qwengine-b70/env):
  QWENGINE_MODELS_ROOT  Base folder for Qwen4 checkpoints (default: $HOME/models/qwengine)
  QWENGINE_MODEL_DIR    Active Qwen4-35B-A3B-NVFP4 directory
  QWENGINE_DFLASH_DIR   DFlash2 draft checkpoint directory (or "none")
  QWENGINE_CONFIG       Config env file path (default: ~/.config/qwengine-b70/env)
  QWENGINE_BUILD_DIR    CMake build directory (default: <repo>/build-bmg)
  QWENGINE_SYCL_AOT     SYCL AOT target (default: intel_gpu_bmg_g31)
  ONEAPI_ROOT           Intel oneAPI install prefix (default: /opt/intel/oneapi)
  ONEAPI_SETVARS        Path to Intel oneAPI setvars.sh (default: $ONEAPI_ROOT/setvars.sh)
  OCLOC_ROOT            Optional directory containing bin/ocloc & lib/ (if ocloc is not on PATH)
  BIN_DIR               Target directory for --install-cmd (default: $HOME/.local/bin)
HELP
}

load_intel_toolchain() {
  local _saved_bin_dir="${BIN_DIR-__UNSET__}"
  local setvars="$ONEAPI_SETVARS"
  if [[ -r "$setvars" ]]; then
    set +euo pipefail
    # shellcheck source=/dev/null
    source "$setvars" --force >/dev/null 2>&1 || true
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

  local tools=(icpx cmake ninja)
  if [[ -n "$SYCL_AOT_TARGET" ]]; then
    tools+=(ocloc)
  fi
  for tool in "${tools[@]}"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "Missing required Intel/build tool: $tool" >&2
      echo "Ensure Intel oneAPI ($setvars) and ocloc (on PATH or via OCLOC_ROOT, or set QWENGINE_SYCL_AOT='') are installed." >&2
      return 1
    fi
  done
}

collect_oneapi_rpath() {
  local dirs=() d
  for d in \
    "$ONEAPI_ROOT/compiler/latest/lib" \
    "$ONEAPI_ROOT/mkl/latest/lib" \
    "$ONEAPI_ROOT/tbb/latest/lib/intel64/gcc4.8" \
    "$ONEAPI_ROOT/tbb/latest/lib" \
    "$ONEAPI_ROOT/umf/latest/lib"; do
    [[ -d "$d" ]] && dirs+=("$(readlink -f -- "$d")")
  done
  if (( ${#dirs[@]} )); then
    (IFS=';'; printf '%s' "${dirs[*]}")
  fi
}

do_build() {
  load_intel_toolchain
  local rpath_joined
  rpath_joined="$(collect_oneapi_rpath)"
  cmake -S "$ROOT" -B "$BUILD_DIR" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=icpx \
    -DQWENGINE_BACKEND=SYCL \
    -DQWENGINE_SYCL_AOT="$SYCL_AOT_TARGET" \
    -DQWENGINE_BUILD_TESTS=ON \
    -DQWENGINE_BUILD_BENCH=ON \
    ${rpath_joined:+-DCMAKE_BUILD_RPATH="$rpath_joined"}
  ninja -C "$BUILD_DIR" -j "$(nproc)" "$@"
  printf '\nBuild complete: %s/apps/\n' "$BUILD_DIR"
}

do_test() {
  load_intel_toolchain
  [[ -d "$BUILD_DIR" ]] || do_build
  ctest --test-dir "$BUILD_DIR" --output-on-failure
}

do_bench() {
  load_intel_toolchain
  [[ -x "$BUILD_DIR/apps/qwengine-bench" ]] || do_build qwengine-bench
  local args=(
    --model-dir "$DEFAULT_MODEL_DIR"
    --ctx 8192 --n-prompt 512 --n-gen 128 --tp 2
  )
  if [[ "$DEFAULT_DFLASH_DIR" != "none" && -f "$DEFAULT_DFLASH_DIR/config.json" ]]; then
    args+=(--dflash-dir "$DEFAULT_DFLASH_DIR" --spec dflash)
  else
    args+=(--spec none)
  fi
  (cd "$ROOT" && "$BUILD_DIR/apps/qwengine-bench" "${args[@]}" "$@")
}

do_serve() {
  exec bash "$ROOT/scripts/qwengine" serve "$@"
}

install_link() {
  local bin="$1" name="$2" target="$3"
  local link="$bin/$name"
  if [[ -L "$link" && "$(readlink -f -- "$link")" == "$(readlink -f -- "$target")" ]]; then
    echo "Already installed: $link -> $target"
  elif [[ -e "$link" || -L "$link" ]]; then
    echo "Skipped (exists and points elsewhere): $link -> $(readlink -- "$link" 2>/dev/null || echo 'regular file')" >&2
    return 1
  else
    ln -s -- "$target" "$link"
    echo "Installed: $link -> $target"
  fi
}

install_command() {
  local bin="${QWENGINE_BIN_DIR:-${BIN_DIR:-$HOME/.local/bin}}"
  if [[ "$bin" == "bin64" ]]; then
    bin="$HOME/.local/bin"
  fi
  mkdir -p -- "$bin"
  install_link "$bin" "qwengine-b70" "$ROOT/scripts/qwengine"
  install_link "$bin" "hf-pull" "$ROOT/scripts/hf-pull"
  install_link "$bin" "qwengine-b70-use-stock" "$ROOT/scripts/use-qwen4-stock.sh"
  install_link "$bin" "qwengine-b70-use-abliterated" "$ROOT/scripts/use-qwen4-abliterated.sh"
  install_link "$bin" "qwengine-b70-use-fp8" "$ROOT/scripts/use-qwen4-fp8.sh"
  install_link "$bin" "qwengine-b70-test-variants" "$ROOT/scripts/test-variants.sh"
  install_link "$bin" "qwengine-b70-quick-install" "$ROOT/scripts/quick-install.sh"
  case ":$PATH:" in
    *":$bin:"*) ;;
    *) printf 'Add to your shell profile:\n  export PATH="%s:$PATH"\n' "$bin" ;;
  esac
  printf '\nInstalled commands:\n'
  printf '  qwengine-b70 start | stop | status | logs | serve | prewarm | build | test\n'
  printf '  qwengine-b70-use-stock [--host ...] [--ctx ...] [--restart]\n'
  printf '  qwengine-b70-use-abliterated [--host ...] [--ctx ...] [--restart]\n'
  printf '  qwengine-b70-use-fp8 [--model-dir ...] [--host ...] [--ctx ...] [--restart]\n'
  printf '  qwengine-b70-test-variants [--variant both|all|stock|abliterated|fp8] [--show-output]\n'
  printf '  qwengine-b70-quick-install [--variant stock|abliterated|fp8] [--test] [--restart]\n'
  printf '  hf-pull <repo_id_or_url> [dest] [--qwengine] [--list] [--dry-run]\n'
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --install) shift; exec bash "$ROOT/scripts/install.sh" "$@" ;;
  --check|--preflight) shift; exec bash "$ROOT/scripts/install.sh" --check "$@" ;;
  --build) shift; do_build "$@"; exit 0 ;;
  --test) shift; do_test "$@"; exit 0 ;;
  --bench) shift; do_bench "$@"; exit 0 ;;
  --serve) shift; do_serve "$@"; exit 0 ;;
  --install-cmd) install_command; exit 0 ;;
  "") ;;
  *) echo "Unknown option: $1 (use --help)" >&2; exit 2 ;;
esac

if [[ ! -t 0 ]]; then
  echo "Run bash setup.sh interactively, or pass --install / --check / --build / --test / --bench / --serve / --install-cmd." >&2
  exit 2
fi

while true; do
  printf '\nQwen4-35B-A3B NVFP4 - qwengine (Intel Arc Pro B70 / %s)\n' "${SYCL_AOT_TARGET:-SYCL JIT}"
  printf 'Dual/Single B70 SYCL Level Zero V2 | NVFP4 MoE + FP8 dense + XMX DPAS + DFlash2\n\n'
  printf '  1) Full B70 bring-up (preflight, build, pull model, install CLI, configure)\n'
  printf '  2) System preflight check (Intel GPUs, oneAPI, ocloc, models)\n'
  printf '  3) Build / rebuild %s (%s)\n' "$(basename -- "$BUILD_DIR")/" "${SYCL_AOT_TARGET:-SYCL JIT}"
  printf '  4) Run GPU test suite (6 ctest suites)\n'
  printf '  5) Start OpenAI server in foreground (Ctrl-C to stop)\n'
  printf '  6) Run dual-B70 benchmark (pp512+tg128, TP=2)\n'
  printf '  7) Install CLI commands into %s\n' "${BIN_DIR:-$HOME/.local/bin}"
  printf '  0) Exit\n\n'
  if ! read -r -p "Choose an option: " choice; then
    printf '\n'
    exit 0
  fi
  case "$choice" in
    1) bash "$ROOT/scripts/install.sh" || true ;;
    2) bash "$ROOT/scripts/install.sh" --check || true ;;
    3) do_build || true ;;
    4) do_test || true ;;
    5) do_serve || true ;;
    6) do_bench || true ;;
    7) install_command || true ;;
    0|q|Q) exit 0 ;;
    *) echo "Choose 0-7." ;;
  esac
done
