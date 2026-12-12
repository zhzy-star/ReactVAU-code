#!/usr/bin/env bash
# Examples: bash ablation/run.sh --dry-run
#           bash ablation/run.sh --stage all --variants full wo_pool
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"
ACTIVATE=true
for argument in "$@"; do
    case "$argument" in --dry-run|--help|-h|summarize) ACTIVATE=false ;; esac
done
if [[ "$ACTIVATE" == true ]]; then
    reactvau_activate_conda
fi
cd "$ABLAT_ROOT"
exec python -B "${SCRIPT_DIR}/run.py" "$@"
