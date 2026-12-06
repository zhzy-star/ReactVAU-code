# Stage-1 DDP training and isolated tests

## Single-frame pipeline modes

Select standalone Fast evaluation with `--eval-mode fast` (the default), or
precompute training scores, train a new Slow, and evaluate Fast+Slow plus HIVAU
with `--eval-mode full`. Full mode skips standalone Fast evaluation.
`--full-pipeline` is an alias for full mode with the same behavior.
`--dataset` selects VAD evaluation datasets; `--dataset none` skips VAD
evaluation while full mode still precomputes scores, trains Slow, and evaluates HIVAU.

Reuse a completed single-frame Fast adapter to skip data generation and Fast
training. Each invocation creates a new run directory and full mode creates
a new Slow checkpoint:

```bash
bash scripts/run_pipeline_single_frame.sh --eval-mode fast \
  --fast-adapter /path/to/training_TIMESTAMP --dataset ucf-crime

bash scripts/run_pipeline_single_frame.sh --eval-mode full \
  --fast-adapter /path/to/training_TIMESTAMP --dataset ucf-crime

# Preview stages without running models or creating output files.
bash scripts/run_pipeline_single_frame.sh --eval-mode full \
  --fast-adapter /path/to/training_TIMESTAMP --dataset both --dry-run

# CPU orchestration checks using mock stages; no real training or evaluation.
conda run -n ReactVAU python -B test/check_pipeline_single_frame.py
```

## Stage-1 DDP checks

The production entry point is `vad/train_paligemma_vad_384_ddp.py`, launched by
`scripts/train/finetune-vad/train_paligemma_vad_384.sh`. It reuses the shared
dataset/model code in `vad/train_paligemma_vad_384.py`. Tests call that same
production implementation and retain their generated data, caches, logs,
checkpoints, and adapters under `test/artifacts/`. Model weights and grid images
are read from the existing project paths; `requirements.txt` is unchanged.

Run from the repository root:

```bash
# Full training: four GPUs, batch 2 per GPU, accumulation 4, global batch 32.
bash scripts/train/finetune-vad/train_paligemma_vad_384.sh

# Real-model smoke test: four GPUs, two optimizer steps, eval every step/save every two,
# global batch 32, no warmup, then saved adapter/processor reload and inference.
bash test/smoke_ddp.sh

# Optional two-GPU mode, retaining global batch 32 (accumulation 8).
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/train/finetune-vad/train_paligemma_vad_384.sh

# Optional single-GPU mode, retaining global batch 32.
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash scripts/train/finetune-vad/train_paligemma_vad_384.sh

# CPU gradient-equivalence checks (also run by the smoke test).
conda run -n ReactVAU python -B test/check_loss_normalization.py

# CPU checkpoint regression: different eval/save intervals, retention, final-step selection.
conda run -n ReactVAU python -B test/check_checkpoint_lifecycle.py
```

The launcher reads the existing `scripts/config/paths.sh` and optional local
overrides. `MODEL_PATH`, `STREAMFOREST_WEIGHTS`, `DATA_PATH`, and `IMAGE_ROOT`
remain configurable. Production outputs default to `PALIGEMMA_TRAIN_ROOT`
(`ckpt/paligemma2-3b-vad-lora-384-combined-binary/`); `OUTPUT_DIR` overrides this
parent directory without a `test/` restriction. Each launch creates one shared,
unique `training_<timestamp>/` directory. Each rank has its own log; only rank 0
writes shared metadata, history, and final adapter files. Exceptions propagate
to torchrun. Runtime files default to `.cache/reactvau/stage1/`, configurable
through `STAGE1_RUNTIME_ROOT` and the individual cache environment variables.
The smoke runner overrides output and runtime paths to keep its files in `test/`.

The implementation targets the pinned environment in `requirements.txt`:
PyTorch 2.5.1, Transformers 4.47.1, Accelerate 0.34.2, PEFT 0.14.0. No dependency
installation or upgrade is performed. Flash Attention is not required.
The launcher lets PyTorch and bitsandbytes select their packaged CUDA runtime;
it does not prepend system CUDA libraries or force a bitsandbytes CUDA version.

Important compatibility changes:

- Bind each process to `LOCAL_RANK`; let Trainer create DDP and shard data.
- Retain video-level train/validation splitting and verify rank agreement.
- Retain non-reentrant gradient checkpointing and disable generation KV cache.
- Normalize the custom loss by supervised tokens across each accumulation
  window and all ranks. Transformers 4.47.1 does not automatically normalize
  this custom per-microbatch loss for gradient accumulation.
- Accept the Transformers 4.47.1 `log(logs, start_time)` interface; reduce
  monitoring probability sums/counts across ranks.
- Let Trainer gather validation predictions before computing global AUC.
- Save every new best checkpoint even outside the periodic save interval.
  Default eval/save intervals remain 250/500 steps; checkpoint rotation protects
  the saved best model. Evaluate the final optimizer step before best-model reload,
  even when it falls outside the evaluation interval.
- Check local adapter files before loading; incomplete checkpoints raise a local
  file error without a Hub lookup or automatic substitution of another model.
- Read the best adapter checkpoint through CPU before copying into each rank's
  model. PEFT 0.14's inferred `cuda` device is resolved as GPU 0 by safetensors,
  which otherwise makes all ranks stage adapter tensors on the same GPU.

Smoke outputs are under `test/artifacts/smoke/<timestamp>/`:

- `launcher.log`: combined torchrun output.
- `smoke_data.json`: references to 74 real grid images, 64 train / 10 validation,
  with no video overlap. Original data and images are unchanged.
- `smoke_report.json`: dependency versions, rank/device and sample-shard checks,
  finite gradient checks, exact cross-rank gradient agreement, LoRA/projector
  updates, global metrics, and saved tensor/processor reload verification.
- `outputs/training_*/`: rank logs, TensorBoard events, periodic/best checkpoints, selected
  adapter, processor, config, histories, and summaries.

The CPU regression forces the best score onto a step outside periodic saving,
then exercises rotation, reload, and final export. A separate case forces the
last step to win outside both periodic intervals. The real-model smoke test also
uses different eval/save intervals and checks that the final exported tensors
exactly match the selected best checkpoint.

The smoke test validates mechanics, not anomaly-detection quality or speedup.
Reload inference uses the same BF16 autocast as Trainer evaluation, and compares
the AUC/accuracy on all ten validation grids against the four-GPU evaluation.
Use its final adapter directory for reload checks only; it is not a trained
benchmark model. Full training outputs include the same adapter/processor files
expected by downstream code; point `PALIGEMMA_LORA_PATH` at the generated run
directory when intentionally using a completed full run.

## ReactVAU four-GPU evaluation smoke test

Set `PALIGEMMA_LORA_PATH` to the trained Fast adapter and `STREAMFOREST_MODEL_PATH`
to the evaluation-compatible Slow adapter/projector directory, then run in the
ReactVAU environment:

```bash
python test/smoke_eval_reactvau_multigpu.py
```

This runs the real models on five short generated videos with four GPUs and one
GPU, then tests two videos across four ranks. It forces Slow triggers only for
the smoke runs and enables deterministic CUDA operations to avoid existing
token-merge reduction variability. It verifies device assignments and disjoint video coverage, compares
query scores and all four metric groups, and checks empty ranks and temporary
shard cleanup. A separate fixture checks that global AUC is computed from merged
predictions and rejects duplicate videos and mismatched frame arrays. Artifacts,
rank logs, and `smoke_report.json` are under `test/artifacts/reactvau_eval/`.
These checks validate execution and aggregation, not model quality or speedup.
