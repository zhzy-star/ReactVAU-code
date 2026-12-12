#!/usr/bin/env bash
# Local overrides: ablation/config.local.sh (ignored by git).
ABLAT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ABLAT_ROOT}/scripts/config/paths_single_frame.sh"
if [[ -f "${ABLAT_ROOT}/ablation/config.local.sh" ]]; then
    source "${ABLAT_ROOT}/ablation/config.local.sh"
fi

# Pin the completed single-frame reference run, never auto-select a latest run.
ABLAT_REFERENCE_RUN="${ABLAT_REFERENCE_RUN:-${ABLAT_ROOT}/eval_results/single_frame_pipeline/20261204_185300_150269}"
export FAST_ADAPTER="${FAST_ADAPTER:-${ABLAT_ROOT}/ckpt/paligemma2-3b-vad-lora-384-combined-binary_single_frame/20261203_232922_25963/training_20261204_093353_392230}"
export PG_CACHE="${PG_CACHE:-${ABLAT_REFERENCE_RUN}/pg_scores_hivau_train_single_frame.json}"
if [[ "$HIVAU_ROOT" == /path/to/HIVAU-70k ]]; then
    export HIVAU_ROOT="${ABLAT_ROOT}/../HIVAU-70k"
fi
if [[ "$HIVAU_VIDEO_ROOT" == /path/to/HIVAU-70k/videos ]]; then
    export HIVAU_VIDEO_ROOT="${HIVAU_ROOT}/videos"
fi
export HIVAU_VIDEO_ROOT="${ABLAT_VIDEO_ROOT:-${HIVAU_VIDEO_ROOT}}"
export HIVAU_TRAIN_JSON="${HIVAU_TRAIN_JSON:-${HIVAU_ROOT}/instruction/merge_instruction_train_final.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export ABLAT_SEED="${ABLAT_SEED:-42}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export GRAD_ACCUM="${GRAD_ACCUM:-2}"
export NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
export MAX_STEPS="${MAX_STEPS:--1}"
export PALIGEMMA_BATCH_SIZE="${PALIGEMMA_BATCH_SIZE:-1}"
export DETERMINISTIC="${DETERMINISTIC:-true}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export BNB_CUDA_VERSION=121
export BITSANDBYTES_NOWELCOME=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="${ABLAT_ROOT}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
