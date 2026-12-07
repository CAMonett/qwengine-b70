#!/usr/bin/env bash
# Offline quick-install / in-place update for an already-built qwengine-b70 (no rebuild, no downloads).
# - Verifies existing build-bmg/ binaries without recompiling
# - Refreshes CLI symlinks in ${QWENGINE_BIN_DIR:-${BIN_DIR:-~/.local/bin}}
# - Preserves existing ~/.config/qwengine-b70/env unless --variant / config flags are passed
# - Optionally runs GPU ctest (--test) and starts/restarts qwengine-b70 (--start / --restart)
set -euo pipefail

SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
ROOT="$(cd -- "$(dirname -- "$SELF")/.." && pwd -P)"
BUILD_DIR="${QWENGINE_BUILD_DIR:-$ROOT/build-bmg}"
CONFIG="${QWENGINE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/qwengine-b70/env}"
QWENGINE="$ROOT/scripts/qwengine"

DO_TEST=0
DO_RESTART=0
DO_START=0
RECONFIGURE=0
PASS_ARGS=()

usage() {
  cat <<'HELP'
Usage: bash scripts/quick-install.sh [options]
   or: qwengine-b70-quick-install [options]

Fast offline install / update using an existing build-bmg/ (no CMake/Ninja build, no network).

Options:
  --variant <name>     Switch/configure variant: stock, abliterated, fp8, both, or all
                       (if omitted and ~/.config/qwengine-b70/env already exists, keeps current config)
  --models-dir <dir>   Base folder for checkpoints (default: $QWENGINE_MODELS_ROOT or ~/models/qwengine)
  --no-dflash          Disable DFlash2 when configuring
  --host <ip>          Update HOST in config
  --port <port>        Update PORT in config
  --ctx <tokens>       Update QWENGINE_CTX in config
  --tp <1|2>           Update QWENGINE_TP in config
  --test               Run the 6-suite GPU ctest suite against existing build-bmg/
  --start              Start qwengine-b70 after installing
  --restart            Restart qwengine-b70 after installing (applies updated binaries immediately)
  -h, --help           Show this help
HELP
}

die() { printf 'quick-install: %s\n' "$*" >&2; exit 1; }

while (( $# )); do
  case "$1" in
    --variant|--models-dir|--host|--port|--ctx|--tp)
      RECONFIGURE=1
      PASS_ARGS+=("$1" "$2")
      shift 2
      ;;
    --no-dflash)
      RECONFIGURE=1
      PASS_ARGS+=("$1")
      shift
      ;;
    --test)
      DO_TEST=1
      shift
      ;;
    --start)
      DO_START=1
      shift
      ;;
    --restart)
      DO_RESTART=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1 (try --help)"
      ;;
  esac
done

[[ -x "$BUILD_DIR/apps/qwengine-serve" && -x "$BUILD_DIR/apps/qwengine" ]] \
  || die "Prebuilt binaries not found in $BUILD_DIR/apps/. Build once first with: bash setup.sh --build"

if [[ -r "$CONFIG" ]] && (( ! RECONFIGURE )); then
  # In-place update: keep existing config, skip build & downloads, refresh CLI symlinks.
  printf '=== qwengine-b70 Offline Quick-Install (in-place update) ===\n'
  printf 'Build:   %s/apps/ (using existing build)\n' "$BUILD_DIR"
  printf 'Config:  %s (preserved)\n\n' "$CONFIG"

  bash "$ROOT/setup.sh" --install-cmd

  if (( DO_TEST )); then
    printf '\n==> Running GPU test suite...\n'
    bash "$ROOT/setup.sh" --test
  fi
else
  # Fresh install or explicit reconfiguration: delegate to install.sh in strict offline + skip-build mode.
  install_args=(--skip-build --offline "${PASS_ARGS[@]}")
  (( DO_TEST )) && install_args+=(--test)
  bash "$ROOT/scripts/install.sh" "${install_args[@]}"
fi

if (( DO_RESTART )); then
  printf '\n==> Restarting qwengine-b70...\n'
  exec "$QWENGINE" restart
elif (( DO_START )); then
  printf '\n==> Starting qwengine-b70...\n'
  exec "$QWENGINE" start
fi
