#!/usr/bin/env bash
# Single-frame fine-tuning ablation. Existing SGF entry points are untouched.
set -eE -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'HELP'
Usage: bash scripts/run_pipeline_single_frame.sh [options]

Default: generate data -> train Fast on 4 GPUs -> evaluate both VAD datasets.
Training always uses the combined UCF-Crime + XD-Violence training dataset.
--dataset controls EVALUATION only; each dataset has separate logs/results.
Full mode precomputes training scores, trains a new Slow, then evaluates
Fast+Slow VAD. It skips the standalone Fast evaluation.

  --eval-mode fast|full  Select standalone Fast or full pipeline (default: fast)
  --dataset both|ucf-crime|xd-violence|none   Evaluation selection (default: both)
  --hivau-root DIR       Dataset root; defaults to paths.sh / sibling HIVAU-70k
  --skip-data            Reuse and validate existing single-frame training data
  --fast-adapter DIR     Reuse a completed single-frame Fast run; skip data/train
  --smoke-test           Run the real-model GPU smoke test before other stages
  --smoke-only           Only run the GPU smoke test, then exit
  --full-pipeline        Alias for --eval-mode full; skips standalone Fast eval
  --test-eval            Evaluate small subsets; data generation/training stay full
  --run-dir DIR          New directory for this run's logs, results and artifacts.env
  --dry-run              Print commands without creating files or running stages
  -h, --help             Show this help

GPU defaults: CUDA_VISIBLE_DEVICES=0,1,2,3; NPROC_PER_NODE=4.
Stage 1: STAGE1_BATCH_SIZE=2; STAGE1_GRAD_ACCUM=32/(GPUs*batch).
Stage 2: STAGE2_BATCH_SIZE=1; STAGE2_GRAD_ACCUM=2.
Other overrides: FAST_EVAL_BATCH_SIZE=16, PRECOMPUTE_BATCH_SIZE=32,
STAGE1_NUM_EPOCHS=1, STAGE2_NUM_EPOCHS=1, VAD_TRAIN_ROOT_SINGLE_FRAME.

Examples:
  bash scripts/run_pipeline_single_frame.sh --dataset both
  bash scripts/run_pipeline_single_frame.sh --dataset ucf-crime
  bash scripts/run_pipeline_single_frame.sh --dataset xd-violence
  bash scripts/run_pipeline_single_frame.sh --eval-mode fast --dataset xd-violence --fast-adapter /path/training_TIMESTAMP
  bash scripts/run_pipeline_single_frame.sh --eval-mode full --dataset both --fast-adapter /path/training_TIMESTAMP
  bash scripts/run_pipeline_single_frame.sh --smoke-only
HELP
}

fail() { echo "ERROR: $*" >&2; exit 1; }
need_value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value"; }
select_eval_mode() {
    case "$1" in
        fast|full) ;;
        *) fail "--eval-mode must be fast or full" ;;
    esac
    [[ -z "$EVAL_MODE" || "$EVAL_MODE" == "$1" ]] || fail "Conflicting evaluation modes: $EVAL_MODE and $1"
    EVAL_MODE="$1"
}

EVAL_DATASET=both
EVAL_MODE=""
SKIP_DATA=false
FAST_ADAPTER=""
RUN_SMOKE=false
SMOKE_ONLY=false
TEST_EVAL=false
DRY_RUN=false
RUN_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --eval-mode) need_value "$@"; select_eval_mode "$2"; shift 2 ;;
        --dataset|--eval-dataset) need_value "$@"; EVAL_DATASET="$2"; shift 2 ;;
        --hivau-root) need_value "$@"; export HIVAU_ROOT="$2"; shift 2 ;;
        --skip-data) SKIP_DATA=true; shift ;;
        --fast-adapter) need_value "$@"; FAST_ADAPTER="$2"; SKIP_DATA=true; shift 2 ;;
        --smoke-test) RUN_SMOKE=true; shift ;;
        --smoke-only) RUN_SMOKE=true; SMOKE_ONLY=true; shift ;;
        --full-pipeline) select_eval_mode full; shift ;;
        --test-eval) TEST_EVAL=true; shift ;;
        --run-dir) need_value "$@"; RUN_DIR="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
EVAL_MODE="${EVAL_MODE:-fast}"
FULL_PIPELINE=false
[[ "$EVAL_MODE" != full ]] || FULL_PIPELINE=true
case "$EVAL_DATASET" in
    both) EVAL_DATASETS=(ucf-crime xd-violence) ;;
    ucf-crime|xd-violence) EVAL_DATASETS=("$EVAL_DATASET") ;;
    none) EVAL_DATASETS=() ;;
    *) fail "--dataset must be both, ucf-crime, xd-violence, or none" ;;
esac

source "${SCRIPT_DIR}/config/paths_single_frame.sh"
cd "$REACTVAU_ROOT"
# Recognize the existing local dataset without putting a machine-specific path
# in the public configuration. Explicit --hivau-root/HIVAU_ROOT takes precedence.
if [[ "$HIVAU_ROOT" == /path/to/HIVAU-70k && -d "${REACTVAU_ROOT}/../HIVAU-70k" ]]; then
    export HIVAU_ROOT="$(cd "${REACTVAU_ROOT}/../HIVAU-70k" && pwd)"
    export HIVAU_VIDEO_ROOT="${HIVAU_ROOT}/videos"
fi
export HIVAU_TRAIN_JSON="${HIVAU_TRAIN_JSON:-${HIVAU_ROOT}/instruction/merge_instruction_train_final.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
[[ "$NPROC_PER_NODE" =~ ^(1|2|4)$ ]] || fail "NPROC_PER_NODE must be 1, 2 or 4"
STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE:-2}"
[[ "$STAGE1_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || fail "Invalid STAGE1_BATCH_SIZE"
if [[ -z "${STAGE1_GRAD_ACCUM:-}" ]]; then
    (( 32 % (NPROC_PER_NODE * STAGE1_BATCH_SIZE) == 0 )) || fail "Set STAGE1_GRAD_ACCUM explicitly"
    STAGE1_GRAD_ACCUM=$((32 / (NPROC_PER_NODE * STAGE1_BATCH_SIZE)))
fi
[[ "$STAGE1_GRAD_ACCUM" =~ ^[1-9][0-9]*$ ]] || fail "Invalid STAGE1_GRAD_ACCUM"
export TARGET_FPS=4 QUERY_INTERVAL=4 IMAGE_SIZE=384 PALIGEMMA_IMAGE_SIZE=384
export PYTHONPATH="${REACTVAU_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
RUN_DIR="${RUN_DIR:-${REACTVAU_ROOT}/eval_results/single_frame_pipeline/${RUN_ID}}"
[[ "$RUN_DIR" == /* ]] || RUN_DIR="${REACTVAU_ROOT}/${RUN_DIR}"
STAGE1_OUTPUT="${PALIGEMMA_TRAIN_ROOT_SINGLE_FRAME}/${RUN_ID}"
STAGE2_OUTPUT="${CKPT_ROOT}/hivau-finetune/reactvau_single_frame_${RUN_ID}"
CURRENT_STAGE=setup

run_stage() {
    local label="$1"
    shift
    CURRENT_STAGE="$label"
    printf '\n[%s]\n' "$label"
    printf '  %q' "$@"
    printf '\n'
    if [[ "$DRY_RUN" == false ]]; then
        "$@" 2>&1 | tee "${RUN_DIR}/${label}.log"
    fi
}

write_artifacts() {
    [[ "$DRY_RUN" == false ]] || return 0
    # %q produces shell-safe exports, including paths containing spaces.
    {
        printf 'export %s=%q\n' HIVAU_ROOT "$HIVAU_ROOT"
        printf 'export %s=%q\n' VAD_TRAIN_ROOT_SINGLE_FRAME "$VAD_TRAIN_ROOT_SINGLE_FRAME"
        printf 'export %s=%q\n' PALIGEMMA_LORA_PATH_SINGLE_FRAME "$PALIGEMMA_LORA_PATH_SINGLE_FRAME"
        printf 'export %s=%q\n' PG_SCORES_PATH_SINGLE_FRAME "$PG_SCORES_PATH_SINGLE_FRAME"
        printf 'export %s=%q\n' REACTVAU_CHECKPOINT_PATH_SINGLE_FRAME "$REACTVAU_CHECKPOINT_PATH"
    } > "${RUN_DIR}/artifacts.env"
}

if [[ "$DRY_RUN" == false ]]; then
    [[ ! -e "$RUN_DIR" ]] || fail "--run-dir already exists; choose a new directory: $RUN_DIR"
    mkdir -p "$RUN_DIR"
    exec > >(tee -a "${RUN_DIR}/pipeline.log") 2>&1
    trap 'status=$?; echo "FAILED: ${CURRENT_STAGE}; exit=${status}; logs=${RUN_DIR}" >&2; exit "$status"' ERR
    reactvau_activate_conda
    python - "$NPROC_PER_NODE" <<'CHECK_GPUS'
import sys, torch
requested = int(sys.argv[1])
if not torch.cuda.is_available() or torch.cuda.device_count() < requested:
    raise RuntimeError(f"Requested {requested} GPUs, found {torch.cuda.device_count()}")
CHECK_GPUS
    reactvau_require_dir "$PALIGEMMA_MODEL_PATH" "PaliGemma backbone"
    reactvau_require_file "$PALIGEMMA_SF_WEIGHTS" "SigLIP-384 weights"
    if [[ "$SMOKE_ONLY" == false ]]; then
        reactvau_require_dir "$HIVAU_ROOT" "HIVAU dataset"
        if [[ -z "$FAST_ADAPTER" && "$SKIP_DATA" == false ]]; then
            reactvau_require_file "${HIVAU_ROOT}/raw_annotations/ucf_database_train.json"
            reactvau_require_file "${HIVAU_ROOT}/raw_annotations/xd_database_train.json"
        fi
        for dataset in "${EVAL_DATASETS[@]}"; do
            prefix=ucf
            [[ "$dataset" != xd-violence ]] || prefix=xd
            reactvau_require_file "${HIVAU_ROOT}/raw_annotations/${prefix}_database_test_anno.txt"
        done
        if [[ "$FULL_PIPELINE" == true ]]; then
            reactvau_require_dir "$STREAMFOREST_MODEL_BASE" "StreamForest backbone"
            reactvau_require_file "$HIVAU_TRAIN_JSON" "HIVAU training JSON array"
            reactvau_require_file "${HIVAU_ROOT}/instruction/merge_instruction_test_final.jsonl"
        fi
    fi
fi
echo "Run directory: $RUN_DIR"
echo "GPUs: $CUDA_VISIBLE_DEVICES; processes: $NPROC_PER_NODE"
echo "Stage-1 global batch: $NPROC_PER_NODE x $STAGE1_BATCH_SIZE x $STAGE1_GRAD_ACCUM = $((NPROC_PER_NODE * STAGE1_BATCH_SIZE * STAGE1_GRAD_ACCUM))"
echo "Evaluation mode: ${EVAL_MODE}; datasets: ${EVAL_DATASET}; subset evaluation: ${TEST_EVAL}"
echo "Training dataset: combined UCF-Crime + XD-Violence; Fast input: last frame, RGB 384x384, 729 tokens"

if [[ "$RUN_SMOKE" == true ]]; then
    run_stage 00_smoke python -B "${REACTVAU_ROOT}/test/check_interfaces_single_frame.py" \
        --gpu-smoke --num-gpus "$NPROC_PER_NODE"
fi
if [[ "$SMOKE_ONLY" == true ]]; then
    echo "Smoke test complete; log directory: $RUN_DIR"
    exit 0
fi

if [[ -z "$FAST_ADAPTER" ]]; then
    if [[ "$SKIP_DATA" == false ]]; then
        run_stage 01_generate_data bash "${REACTVAU_ROOT}/scripts/gen_data/gen_train_data_single_frame.sh" \
            --data-dir "$HIVAU_ROOT"
    fi
    if [[ "$DRY_RUN" == false ]]; then
        CURRENT_STAGE=validate_training_data
        python - "${VAD_TRAIN_ROOT_SINGLE_FRAME}/combined_train_binary.json" "$VAD_TRAIN_ROOT_SINGLE_FRAME" <<'CHECK_DATA'
import json, sys
from pathlib import Path
from PIL import Image
from vad.input_single_frame import input_metadata
records = json.loads(Path(sys.argv[1]).read_text())
if not records:
    raise ValueError("Single-frame training dataset is empty")
expected = input_metadata()
for item in records:
    if any(item.get(k) != v for k, v in expected.items()):
        raise ValueError("Use a single-frame dataset, not an SGF dataset")
    if not (Path(sys.argv[2]) / item['image']).is_file():
        raise FileNotFoundError(item['image'])
with Image.open(Path(sys.argv[2]) / records[0]['image']) as image:
    if image.size != (384, 384) or image.mode != 'RGB':
        raise ValueError("Expected RGB 384x384 training images")
print(f"Validated {len(records)} single-frame training samples")
CHECK_DATA
    fi
    run_stage 02_train_fast env OUTPUT_DIR="$STAGE1_OUTPUT" \
        DATA_PATH="${VAD_TRAIN_ROOT_SINGLE_FRAME}/combined_train_binary.json" IMAGE_ROOT="$VAD_TRAIN_ROOT_SINGLE_FRAME" \
        MODEL_PATH="$PALIGEMMA_MODEL_PATH" STREAMFOREST_WEIGHTS="$PALIGEMMA_SF_WEIGHTS" \
        BATCH_SIZE="$STAGE1_BATCH_SIZE" GRAD_ACCUM="$STAGE1_GRAD_ACCUM" \
        NUM_EPOCHS="${STAGE1_NUM_EPOCHS:-1}" MAX_STEPS="${STAGE1_MAX_STEPS:--1}" \
        bash "${REACTVAU_ROOT}/scripts/train/finetune-vad/train_paligemma_vad_384_single_frame.sh"
    if [[ "$DRY_RUN" == true ]]; then
        FAST_ADAPTER="${STAGE1_OUTPUT}/training_<timestamp>"
    else
        CURRENT_STAGE=select_fast_adapter
        FAST_ADAPTER="$(python - "$STAGE1_OUTPUT" <<'SELECT_ADAPTER'
import sys
from pathlib import Path
runs = list(Path(sys.argv[1]).glob('training_*'))
if len(runs) != 1:
    raise RuntimeError(f"Expected exactly one run from this launch, found {runs}")
print(runs[0].resolve())
SELECT_ADAPTER
)"
    fi
fi
[[ "$FAST_ADAPTER" == /* ]] || FAST_ADAPTER="${REACTVAU_ROOT}/${FAST_ADAPTER}"
export PALIGEMMA_LORA_PATH_SINGLE_FRAME="$FAST_ADAPTER"
export PALIGEMMA_LORA_PATH="$FAST_ADAPTER"
if [[ "$DRY_RUN" == false ]]; then
    CURRENT_STAGE=validate_fast_adapter
    python - "$FAST_ADAPTER" "$PALIGEMMA_SF_WEIGHTS" <<'CHECK_ADAPTER'
import sys
from pathlib import Path
from vad.input_single_frame import validate_fast_configuration
p = Path(sys.argv[1])
validate_fast_configuration(384, sys.argv[2], str(p))
for filename in ('adapter_config.json', 'preprocessor_config.json', 'metrics_summary.json'):
    if not (p / filename).is_file():
        raise FileNotFoundError(p / filename)
if not any((p / f'adapter_model.{ext}').is_file() for ext in ('safetensors', 'bin')):
    raise FileNotFoundError(f"Missing Fast adapter weights: {p}")
print(f"Selected completed single-frame Fast adapter: {p}")
CHECK_ADAPTER
fi
write_artifacts

# Standalone Fast evaluation and full evaluation are separate modes.
if [[ "$EVAL_MODE" == fast ]]; then
    for dataset in "${EVAL_DATASETS[@]}"; do
        run_stage "03_fast_eval_${dataset}" env DATASET="$dataset" TEST_MODE="$TEST_EVAL" \
            VIDEO_DIR="$HIVAU_ROOT" LORA_PATH="$FAST_ADAPTER" \
            MODEL_PATH="$PALIGEMMA_MODEL_PATH" STREAMFOREST_WEIGHTS="$PALIGEMMA_SF_WEIGHTS" \
            BATCH_SIZE="${FAST_EVAL_BATCH_SIZE:-16}" OUTPUT_PATH="${RUN_DIR}/fast/${dataset}" \
            bash "${REACTVAU_ROOT}/scripts/eval/run_eval_paligemma_detect_single_frame.sh"
    done
else
    echo "Full mode: skipping standalone Fast evaluation."
fi

if [[ "$FULL_PIPELINE" == true ]]; then
    # Per-run caches cannot accidentally resume another Fast adapter's scores.
    export PG_SCORES_PATH_SINGLE_FRAME="${RUN_DIR}/pg_scores_hivau_train_single_frame.json"
    export PG_SCORES_PATH="$PG_SCORES_PATH_SINGLE_FRAME"
    gpus_per_worker=2
    [[ "$NPROC_PER_NODE" != 1 ]] || gpus_per_worker=1
    run_stage 04_precompute_scores bash "${REACTVAU_ROOT}/scripts/precompute/precompute_pg_scores_single_frame.sh" \
        --num-gpus "$NPROC_PER_NODE" --gpus-per-worker "$gpus_per_worker" \
        --batch-size "${PRECOMPUTE_BATCH_SIZE:-32}" --resume
    if [[ "$DRY_RUN" == false ]]; then
        CURRENT_STAGE=validate_precomputed_scores
        python - "$HIVAU_TRAIN_JSON" "$PG_SCORES_PATH_SINGLE_FRAME" "$FAST_ADAPTER" <<'CHECK_SCORES'
import json, os, sys
from pathlib import Path
from vad.input_single_frame import validate_score_entries
annotations = json.loads(Path(sys.argv[1]).read_text())
scores = json.loads(Path(sys.argv[2]).read_text())
validate_score_entries(scores, adapter_path=os.path.realpath(sys.argv[3]))
missing = {item['video'] for item in annotations if 'video' in item} - scores.keys()
if not scores or missing or any(not entry['pg_scores'] for entry in scores.values()):
    raise ValueError(f"PG scores incomplete: {len(missing)} videos missing")
print(f"Validated {len(scores)} complete single-frame score sequences")
CHECK_SCORES
    fi
    run_stage 05_train_slow env OUTPUT_DIR="$STAGE2_OUTPUT" MID_RUN_NAME="reactvau_single_frame_${RUN_ID}" \
        DATA_JSON="$HIVAU_TRAIN_JSON" DATA_ROOT="$HIVAU_VIDEO_ROOT" \
        BATCH_SIZE="${STAGE2_BATCH_SIZE:-1}" GRAD_ACCUM="${STAGE2_GRAD_ACCUM:-2}" \
        NUM_TRAIN_EPOCHS="${STAGE2_NUM_EPOCHS:-1}" MAX_STEPS="${STAGE2_MAX_STEPS:--1}" \
        bash "${REACTVAU_ROOT}/scripts/train/finetune-hivau/finetune_reactvau_single_frame.sh"
    export REACTVAU_CHECKPOINT_PATH_SINGLE_FRAME="$STAGE2_OUTPUT"
    export REACTVAU_CHECKPOINT_PATH="$STAGE2_OUTPUT"
    if [[ "$DRY_RUN" == false ]]; then
        for filename in adapter_config.json non_lora_trainables.bin; do
            reactvau_require_file "${STAGE2_OUTPUT}/${filename}" "completed Slow adapter"
        done
    fi
    write_artifacts
    for dataset in "${EVAL_DATASETS[@]}"; do
        threshold="${UCF_ANOMALY_THRESHOLD:-0.3486}"
        [[ "$dataset" != xd-violence ]] || threshold="${XD_ANOMALY_THRESHOLD:-0.4073}"
        run_stage "06_full_eval_${dataset}" env DATASET="$dataset" TEST_MODE="$TEST_EVAL" \
            VIDEO_DIR="$HIVAU_ROOT" STREAMFOREST_MODEL_PATH="$STAGE2_OUTPUT" \
            ANOMALY_THRESHOLD="$threshold" OUTPUT_PATH="${RUN_DIR}/full/${dataset}" \
            bash "${REACTVAU_ROOT}/scripts/eval/run_eval_reactvau_detect_single_frame.sh"
    done
fi

if [[ "$DRY_RUN" == true ]]; then
    echo "Dry run complete; no stages were executed. Planned Fast adapter: $FAST_ADAPTER"
else
    echo "Pipeline complete. Fast adapter: $FAST_ADAPTER"
fi
echo "Logs and per-dataset results: $RUN_DIR"
echo "Reusable paths: ${RUN_DIR}/artifacts.env"
