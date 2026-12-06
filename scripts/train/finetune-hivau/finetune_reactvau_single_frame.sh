#!/bin/bash

# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# ReactVAU HIVAU finetuning on a single node with four GPUs by default.
# Set CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 for single-GPU training.

set -eo pipefail

# ==========================================
# 1. Environment Setup
# ==========================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../config/paths_single_frame.sh"

PROJECT_ROOT="${REACTVAU_ROOT}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT"

reactvau_activate_conda

export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export TOKENIZERS_PARALLELISM=false
export CUDA_LAUNCH_BLOCKING=0
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
export BNB_CUDA_VERSION=121
export BITSANDBYTES_NOWELCOME=1

# torch.distributed.run assigns rank and world-size variables to each worker.
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ||
      ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ||
      ! "$GRAD_ACCUM" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NPROC_PER_NODE, BATCH_SIZE, and GRAD_ACCUM must be positive integers"
    exit 1
fi

# ==========================================
# 2. Model, Data, and Output
# ==========================================
LLM_VERSION="${LLM_VERSION:-${STREAMFOREST_MODEL_BASE}}"
VISION_MODEL_VERSION="${VISION_MODEL_VERSION:-google/siglip-so400m-patch14-384}"

DATA_JSON="${DATA_JSON:-${HIVAU_TRAIN_JSON}}"
DATA_ROOT="${DATA_ROOT:-${HIVAU_VIDEO_ROOT}}"
PG_SCORES_PATH="${PG_SCORES_PATH:-${REACTVAU_ROOT}/precomputed/pg_scores_hivau_train.json}"

TUNABLE_PARTS="${TUNABLE_PARTS:-mm_mlp_adapter,mm_language_model}"
LORA_ENABLE="${LORA_ENABLE:-True}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-16}"

MM_PROJECTOR_TYPE="${MM_PROJECTOR_TYPE:-tome729_fstw_pemf}"
PROMPT_VERSION="${PROMPT_VERSION:-qwen_2}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
MID_RUN_NAME="${MID_RUN_NAME:-hivau_single_frame_ft_${NPROC_PER_NODE}gpu_qlora_$(date +"%Y%m%d_%H%M%S")}"
OUTPUT_DIR="${OUTPUT_DIR:-ckpt/hivau-finetune/${MID_RUN_NAME}}"
mkdir -p "${OUTPUT_DIR}/runs"

# Generate a local YAML so DATA_JSON, DATA_ROOT, and PG_SCORES_PATH remain
# easy to override from the command line.
DATA_VERSION="${OUTPUT_DIR}/hivau_finetune_local.yaml"
cat > "$DATA_VERSION" <<EOF
datasets:
  - json_path: ${DATA_JSON}
    data_root: ${DATA_ROOT}
    sampling_strategy: all
    media_type: video
    video_read_type: decord
pg_scores_path: ${PG_SCORES_PATH}
EOF

# ==========================================
# 3. Pre-flight Checks
# ==========================================
echo "=========================================="
echo "ReactVAU HIVAU Finetune (${NPROC_PER_NODE} GPUs, 4-bit QLoRA)"
echo "=========================================="
echo "Date: $(date)"
echo "Project: $PROJECT_ROOT"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "CUDA: $(nvcc --version 2>/dev/null | grep release || echo 'N/A')"
echo "GPUs: ${NPROC_PER_NODE} (visible: ${CUDA_VISIBLE_DEVICES})"
echo "Batch size per GPU: ${BATCH_SIZE}"
echo "Gradient accumulation: ${GRAD_ACCUM}"
echo "Effective batch size: $((NPROC_PER_NODE * BATCH_SIZE * GRAD_ACCUM))"
echo "Output: ${OUTPUT_DIR}"
echo "Data YAML: ${DATA_VERSION}"
echo ""

python - "$NPROC_PER_NODE" <<'PY'
import sys
import torch

requested = int(sys.argv[1])
available = torch.cuda.device_count()
if not torch.cuda.is_available() or available < requested:
    raise SystemExit(f"ERROR: Requested {requested} GPUs, but only {available} CUDA GPUs are visible")
PY

if [ ! -d "$LLM_VERSION" ]; then
    echo "ERROR: LLM checkpoint not found: $LLM_VERSION"
    exit 1
fi
if [ -z "$DATA_JSON" ] || [ ! -f "$DATA_JSON" ]; then
    echo "ERROR: HIVAU training JSON is not configured or not found: $DATA_JSON"
    echo "Set HIVAU_TRAIN_JSON in scripts/config/paths.local.sh or pass DATA_JSON=/path/to/train.json."
    exit 1
fi
if [ ! -d "$DATA_ROOT" ]; then
    echo "ERROR: HIVAU video root not found: $DATA_ROOT"
    exit 1
fi
if [ ! -f "$PG_SCORES_PATH" ]; then
    echo "ERROR: PG scores file not found: $PG_SCORES_PATH"
    echo "Run scripts/precompute/precompute_pg_scores_single_frame.py first, or set PG_SCORES_PATH."
    exit 1
fi
# The existing Stage-2 loader uses sampled_idx // 4, matching this cache.
python - "$PG_SCORES_PATH" <<'CHECK_SCORES'
import json, sys
from vad.input_single_frame import validate_score_entries
with open(sys.argv[1]) as handle:
    scores = json.load(handle)
if not scores:
    raise ValueError("Single-frame scores must be nonempty")
validate_score_entries(scores)
CHECK_SCORES
echo "PG scores: $PG_SCORES_PATH ($(du -h "$PG_SCORES_PATH" | cut -f1))"
echo "=========================================="
echo ""

# ==========================================
# 4. Run Training
# ==========================================
# Export LoRA + trained projector for the pipeline's BF16 evaluation; frozen
# QLoRA base tensors must be reloaded from STREAMFOREST_MODEL_BASE instead.
set +e
python -u -m torch.distributed.run \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    llava/train/train_mem.py \
    --deepspeed scripts/deepspeed/zero1.json \
    --model_name_or_path ${LLM_VERSION} \
    --version ${PROMPT_VERSION} \
    --data_path ${DATA_VERSION} \
    --vision_tower ${VISION_MODEL_VERSION} \
    --mm_tunable_parts ${TUNABLE_PARTS} \
    --mm_vision_tower_lr 2e-6 \
    --mm_vision_select_layer -2 \
    --mm_projector_type ${MM_PROJECTOR_TYPE} \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    \
    --lora_enable ${LORA_ENABLE} \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout 0.05 \
    --lora_bias "none" \
    --save_trainable_non_lora_only True \
    --attn_implementation sdpa \
    \
    --bits 4 \
    --quant_type "nf4" \
    --double_quant True \
    --bf16 True \
    \
    --run_name ${MID_RUN_NAME} \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --max_steps "${MAX_STEPS}" \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 3 \
    --learning_rate 1e-5 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 100 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard \
    --dataloader_drop_last True \
    \
    --frames_upbound 64 \
    --frames_lowbound 4 \
    --time_msg short_online_v2 \
    --local_num_frames 1 \
    --vision_encode_type image_video_memory_batch \
    --sample_type dynamic_fps1 \
    --mm_pos_num_frames 1 \
    --mm_num_compress_latents 128 \
    --mm_num_compress_query_type pooling \
    --mm_close_init True \
    --mm_local_num_frames 1 \
    2>&1 | tee "${OUTPUT_DIR}/runs/${MID_RUN_NAME}.log"

EXIT_CODE=$?
set -e
echo ""
echo "=========================================="
echo "Training finished at $(date)"
echo "Exit code: $EXIT_CODE"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
exit $EXIT_CODE
