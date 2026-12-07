#!/usr/bin/env bash
# Turnkey bootstrap for qwengine-b70 on Intel Arc Pro B70 / Battlemage (SYCL Level Zero V2).
# Runs scripts/install.sh (or delegates to setup.sh if --menu is passed).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "${1:-}" == "--menu" ]]; then
  shift
  exec bash "$ROOT/setup.sh" "$@"
fi
exec bash "$ROOT/scripts/install.sh" "$@"
