#!/usr/bin/env bash
set -e -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../config/paths_single_frame.sh"
reactvau_activate_conda
cd "${REACTVAU_ROOT}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REACTVAU_ROOT}:${PYTHONPATH:-}"
reactvau_require_dir "${PALIGEMMA_LORA_PATH}" "completed single-frame Fast adapter"
exec python scripts/precompute/precompute_pg_scores_single_frame.py "$@"
