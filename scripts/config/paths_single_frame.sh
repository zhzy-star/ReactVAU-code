#!/usr/bin/env bash
# Load machine/backbone paths, then select separate ablation artifacts.
_SINGLE_FRAME_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${REACTVAU_CONFIG:-${_SINGLE_FRAME_CONFIG_DIR}/paths.sh}"

# Namespaced overrides prevent an existing SGF environment/local config from
# silently selecting grid data, adapters, or score caches.
export VAD_TRAIN_ROOT="${VAD_TRAIN_ROOT_SINGLE_FRAME:-${REACTVAU_ROOT}/vad/vad_data/paligemma_train_single_frame}"
export PALIGEMMA_TRAIN_ROOT="${PALIGEMMA_TRAIN_ROOT_SINGLE_FRAME:-${CKPT_ROOT}/paligemma2-3b-vad-lora-384-combined-binary_single_frame}"
# Set this to training_<timestamp> after training; no SGF adapter fallback.
export PALIGEMMA_LORA_PATH="${PALIGEMMA_LORA_PATH_SINGLE_FRAME:-${PALIGEMMA_TRAIN_ROOT}/training_384}"
export PG_SCORES_PATH="${PG_SCORES_PATH_SINGLE_FRAME:-${REACTVAU_ROOT}/precomputed/pg_scores_hivau_train_single_frame.json}"
export VAD_TRAIN_ROOT_SINGLE_FRAME="${VAD_TRAIN_ROOT}"
export PALIGEMMA_TRAIN_ROOT_SINGLE_FRAME="${PALIGEMMA_TRAIN_ROOT}"
export PALIGEMMA_LORA_PATH_SINGLE_FRAME="${PALIGEMMA_LORA_PATH}"
export PG_SCORES_PATH_SINGLE_FRAME="${PG_SCORES_PATH}"
export STAGE1_RUNTIME_ROOT="${STAGE1_RUNTIME_ROOT_SINGLE_FRAME:-${REACTVAU_ROOT}/.cache/reactvau/stage1_single_frame}"
# By default keep the same Slow weights for a Fast-only inference ablation.
# Set the namespaced path after optional single-frame-guided Stage-2 training.
export REACTVAU_CHECKPOINT_PATH="${REACTVAU_CHECKPOINT_PATH_SINGLE_FRAME:-${REACTVAU_CHECKPOINT_PATH}}"
