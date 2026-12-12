#!/usr/bin/env bash
set -euo pipefail
DEBUG_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${DEBUG_SCRIPT_DIR}/../config.sh"
reactvau_activate_conda
cd "$ABLAT_ROOT"
exec python -B -m ablation.debug.resume "$@"
