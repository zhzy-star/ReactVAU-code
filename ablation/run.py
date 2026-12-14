"""Run independent 4-GPU Slow training and single-frame VAD ablations.

Smoke tests require --smoke. --dry-run only prints commands, without writes,
model imports, GPU checks, or validation of large input files.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation.variants import VARIANTS, specification


def timestamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def configuration():
    def path(name, fallback):
        return str(Path(os.environ.get(name, fallback)).expanduser().resolve())

    dataset = path("HIVAU_ROOT", ROOT.parent / "HIVAU-70k")
    return {
        "fast_adapter": path("FAST_ADAPTER", ROOT / "ckpt/unused"),
        "pg_cache": path("PG_CACHE", ROOT / "precomputed/unused.json"),
        "train_json": path("HIVAU_TRAIN_JSON", Path(dataset) / "instruction/merge_instruction_train_final.json"),
        "video_root": path("HIVAU_VIDEO_ROOT", Path(dataset) / "videos"),
        "dataset_root": dataset,
        "slow_base": path("STREAMFOREST_MODEL_BASE", ROOT / "ckpt/StreamForest-Qwen2-7B_Siglip"),
        "pg_base": path("PALIGEMMA_MODEL_PATH", ROOT / "ckpt/paligemma2-3b-mix-448"),
        "pg_vision": path("PALIGEMMA_SF_WEIGHTS", ROOT / "ckpt/extracted_weights/streamforest_vision_encoder_with_prefix.safetensors"),
        "vision_tower": os.environ.get("VISION_MODEL_VERSION", "google/siglip-so400m-patch14-384"),
        "nproc": int(os.environ.get("NPROC_PER_NODE", "4")),
        "seed": int(os.environ.get("ABLAT_SEED", "42")),
        "batch_size": int(os.environ.get("BATCH_SIZE", "1")),
        "grad_accum": int(os.environ.get("GRAD_ACCUM", "2")),
        "epochs": float(os.environ.get("NUM_TRAIN_EPOCHS", "1")),
        "max_steps": int(os.environ.get("MAX_STEPS", "-1")),
        "pg_batch_size": int(os.environ.get("PALIGEMMA_BATCH_SIZE", "1")),
        "deterministic": os.environ.get("DETERMINISTIC", "true").lower() == "true",
        "thresholds": {"ucf-crime": 0.3486, "xd-violence": 0.4073},
        "fusion_alpha": 0.4,
        "pool_threshold": 0.6,
        "online_smooth_alpha": 0.6,
        "online_smooth_beta": 0.95,
    }


def preflight(config, training, datasets):
    if config["nproc"] != 4:
        raise ValueError("This experiment uses 4 GPUs; NPROC_PER_NODE must be 4")
    if min(config["batch_size"], config["grad_accum"], config["pg_batch_size"]) < 1:
        raise ValueError("Batch sizes and gradient accumulation must be positive")
    if config["batch_size"] != 1:
        raise ValueError("The existing PG-score collator supports one video per GPU; use BATCH_SIZE=1")
    if config["epochs"] <= 0 or config["max_steps"] == 0 or config["max_steps"] < -1:
        raise ValueError("Use positive epochs and MAX_STEPS=-1 or a positive step count")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError("Four visible CUDA GPUs are required")
    for key in ("fast_adapter", "slow_base", "pg_base", "dataset_root", "video_root"):
        if not Path(config[key]).is_dir():
            raise FileNotFoundError(f"{key}: {config[key]}")
    if (Path(config["slow_base"]) / "adapter_config.json").exists():
        raise ValueError("slow_base must be the shared Stage-2 initial backbone, not a trained LoRA")
    from vad.input_single_frame import validate_fast_configuration, validate_score_entries
    validate_fast_configuration(384, config["pg_vision"], config["fast_adapter"])
    for dataset in datasets:
        prefix = "ucf" if dataset == "ucf-crime" else "xd"
        anno = Path(config["dataset_root"]) / f"raw_annotations/{prefix}_database_test_anno.txt"
        if not anno.is_file():
            raise FileNotFoundError(anno)
    if not training:
        return {}
    cache_path = Path(config["pg_cache"])
    scores = json.loads(cache_path.read_text())
    if not scores:
        raise ValueError("PG cache is empty")
    validate_score_entries(scores, adapter_path=config["fast_adapter"])
    for video, entry in scores.items():
        values = entry["pg_scores"]
        if not values or not all(isinstance(v, (float, int)) and math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid/empty PG scores: {video}")
        if entry.get("sample_interval", 0) <= 0:
            raise ValueError(f"Invalid sample interval: {video}")
    samples = json.loads(Path(config["train_json"]).read_text())
    if not isinstance(samples, list) or not samples:
        raise ValueError("Training annotation must be a nonempty JSON list")
    videos = {sample["video"] for sample in samples if "video" in sample}
    missing = []
    for video in videos:
        # The upstream loader matches video_file.endswith(cache_key).
        # Generate path suffixes in O(path depth), without N*M cache scans here.
        parts = Path(video).parts
        matches = ["/".join(parts[i:]) for i in range(len(parts)) if "/".join(parts[i:]) in scores]
        if len(matches) != 1:
            missing.append(video)
    if missing:
        raise ValueError(f"PG cache coverage is missing/ambiguous for {len(missing)} videos: {missing[:5]}")
    return {"cache_entries": len(scores), "training_samples": len(samples), "training_videos": len(videos)}


def launcher(config, script):
    return [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
            "--nnodes=1", f"--nproc_per_node={config['nproc']}", str(ROOT / "ablation" / script)]


def training_command(config, variant, folder):
    slow = folder / "slow"
    command = launcher(config, "train.py")
    command += ["--ablation-variant", variant, "--ablation-audit-dir", str(folder / "train_audit"),
                "--ablation-seed", str(config["seed"])]
    options = {
        "deepspeed": ROOT / "scripts/deepspeed/zero1.json",
        "model_name_or_path": config["slow_base"], "version": "qwen_2",
        "data_path": folder / "train_data.yaml", "vision_tower": config["vision_tower"],
        "mm_tunable_parts": "mm_mlp_adapter,mm_language_model", "mm_vision_tower_lr": "2e-6",
        "mm_vision_select_layer": -2, "mm_projector_type": "tome729_fstw_pemf",
        "mm_use_im_start_end": False, "mm_use_im_patch_token": False, "group_by_modality_length": True,
        "lora_enable": True, "lora_r": 64, "lora_alpha": 16, "lora_dropout": 0.05, "lora_bias": "none",
        "save_trainable_non_lora_only": True, "attn_implementation": "sdpa",
        "bits": 4, "quant_type": "nf4", "double_quant": True, "bf16": True,
        "run_name": f"single_frame_memory_{variant}", "output_dir": slow,
        "num_train_epochs": config["epochs"], "max_steps": config["max_steps"],
        "per_device_train_batch_size": config["batch_size"], "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": config["grad_accum"], "evaluation_strategy": "no",
        "save_strategy": "steps", "save_steps": 500, "save_total_limit": 3,
        "learning_rate": "1e-5", "weight_decay": 0.0, "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine", "logging_steps": 100, "model_max_length": 8192,
        "gradient_checkpointing": True, "dataloader_num_workers": 4, "lazy_preprocess": True,
        "report_to": "tensorboard", "logging_dir": folder / "tensorboard", "dataloader_drop_last": True,
        "frames_upbound": 64, "frames_lowbound": 4, "time_msg": "short_online_v2",
        "local_num_frames": 1, "vision_encode_type": "image_video_memory_batch", "sample_type": "dynamic_fps1",
        "mm_pos_num_frames": 1, "mm_num_compress_latents": 128, "mm_num_compress_query_type": "pooling",
        # Accelerate 0.x rejects explicit data_seed; Trainer uses seed as its
        # sampler fallback, and train.py seeds model construction beforehand.
        "mm_close_init": True, "mm_local_num_frames": 1, "seed": config["seed"],
    }
    if config.get("smoke_test"):
        options.update(logging_steps=1, report_to="none", save_steps=1)
    for key, value in options.items():
        command.extend([f"--{key}", str(value)])
    if config.get("smoke_test"):
        command.append("--ablation-smoke")
    return command


def evaluation_command(config, variant, dataset, folder, attempt):
    output = folder / "vad" / dataset / attempt
    prefix = "ucf" if dataset == "ucf-crime" else "xd"
    command = launcher(config, "eval_vad.py")
    options = {
        "ablation-variant": variant, "ablation-audit-dir": output / "audit",
        "paligemma-model-path": config["pg_base"], "paligemma-lora-path": config["fast_adapter"],
        "paligemma-image-size": 384, "paligemma-streamforest-weights": config["pg_vision"],
        "paligemma-vision-feature-layer": -2, "paligemma-attn": "sdpa",
        "streamforest-model-path": folder / "slow", "streamforest-model-base": config["slow_base"],
        "streamforest-conv-template": "qwen_2", "streamforest-time-msg": "short_online_v2",
        "streamforest-quantization": "none", "anomaly-threshold": config["thresholds"][dataset],
        "pool-threshold": config["pool_threshold"], "trigger-mode": "score", "sf-scoring-method": "binary",
        "sf-prompt-style": "skeptical", "score-fusion": "weighted", "fusion-alpha": config["fusion_alpha"],
        "target-fps": 4, "query-interval": 4, "batch-size": config["pg_batch_size"],
        "online-smooth-alpha": config["online_smooth_alpha"], "online-smooth-beta": config["online_smooth_beta"],
        "dataset": dataset, "video-dir": config["dataset_root"],
        "anno-path": Path(config["dataset_root"]) / f"raw_annotations/{prefix}_database_test_anno.txt",
        "output-path": output,
    }
    for key, value in options.items():
        command.extend([f"--{key}", str(value)])
    command += ["--enable-memory-enhancement", "--save-video-scores"]
    if VARIANTS[variant]["current"]:
        command.append("--enable-rt-anomaly")
    if config["deterministic"]:
        command.append("--deterministic")
    return command


def execute(command, log_path, env):
    print(shlex.join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        log.write("\n" + shlex.join(command) + "\n")
        log.flush()
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def validate_checkpoint(path):
    for filename in ("adapter_config.json", "config.json", "non_lora_trainables.bin", "memory_ablation.json"):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    if not any((path / filename).is_file() for filename in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"Missing Slow adapter weights: {path}")


def input_fingerprints(config, training):
    adapter = Path(config["fast_adapter"])
    weights = [adapter / name for name in ("adapter_model.safetensors", "adapter_model.bin") if (adapter / name).is_file()]
    if len(weights) != 1:
        raise ValueError(f"Expected one unambiguous Fast adapter weights file: {adapter}")
    values = {
        "fast_adapter_config": digest(adapter / "adapter_config.json"),
        "fast_adapter_weights": digest(weights[0]),
        "slow_base_config": digest(Path(config["slow_base"]) / "config.json"),
        "pg_base_config": digest(Path(config["pg_base"]) / "config.json"),
        "pg_vision": digest(Path(config["pg_vision"])),
    }
    if training:
        values.update({"pg_cache": digest(Path(config["pg_cache"])),
                       "train_json": digest(Path(config["train_json"]))})
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "eval", "summarize"), default="all")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--datasets", nargs="+", choices=("ucf-crime", "xd-violence"), default=["ucf-crime", "xd-violence"])
    parser.add_argument("--run-dir", type=Path, help="All artifacts stay under ablation/runs/")
    parser.add_argument("--resume", action="store_true", help="Explicitly resume the same training protocol")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only; no smoke tests or writes")
    parser.add_argument("--cuda-sync", action=argparse.BooleanOptionalAction, default=True,
                        help="Synchronize training CUDA calls (default: enabled)")
    parser.add_argument("--memory-log", action=argparse.BooleanOptionalAction, default=True,
                        help="Record per-rank memory and SigLIP softmax diagnostics (default: enabled)")
    parser.add_argument("--smoke", action="store_true",
                        help="Explicit 4-GPU training smoke: 16 long videos, 2 optimizer steps, independent output")
    args = parser.parse_args()
    if args.smoke and (args.stage != "train" or not args.cuda_sync or not args.memory_log):
        parser.error("--smoke requires --stage train with CUDA sync and memory logs enabled")
    if len(set(args.variants)) != len(args.variants) or len(set(args.datasets)) != len(args.datasets):
        parser.error("Duplicate variants/datasets are not allowed")
    if args.stage in ("eval", "summarize") and args.run_dir is None:
        parser.error("--run-dir is required for eval/summarize")
    run_dir = (args.run_dir or ROOT / "ablation/runs" /
               (f"smoke_run_{timestamp()}" if args.smoke else timestamp())).resolve()
    if not run_dir.is_relative_to((ROOT / "ablation/runs").resolve()):
        parser.error("--run-dir must be inside ablation/runs/")
    if args.stage == "summarize":
        if args.dry_run:
            print(f"Would summarize: {run_dir}")
            return
        if not (run_dir / "run_manifest.json").is_file():
            raise FileNotFoundError(run_dir / "run_manifest.json")
        from ablation.summarize import collect
        collect(run_dir)
        return
    from ablation.debug.runtime import execute_training, training_environment, validate_sources
    if args.stage in ("all", "train"):
        os.environ.update(training_environment(os.environ, args.cuda_sync, args.memory_log))
    config = configuration()
    original_config = dict(config)
    if args.smoke:
        config.update(train_json=str(run_dir / "fixtures/train_samples.json"), max_steps=2, smoke_test=True)
    training = args.stage in ("all", "train")
    attempt = timestamp()
    if args.dry_run:
        if config["nproc"] != 4:
            parser.error("NPROC_PER_NODE must be 4")
        print(json.dumps({"run_dir": str(run_dir), "config": config,
                          "training_runtime": {"cuda_sync": args.cuda_sync,
                                               "memory_log": args.memory_log}}, indent=2))
        for variant in args.variants:
            folder = run_dir / variant
            if training:
                print(shlex.join(training_command(config, variant, folder)))
            if args.stage in ("all", "eval"):
                for dataset in args.datasets:
                    print(shlex.join(evaluation_command(config, variant, dataset, folder, attempt)))
        return
    if training and run_dir.exists() and not args.resume:
        parser.error("Run directory already exists; use a fresh directory or explicit --resume")
    if args.smoke:
        if (run_dir / "run_manifest.json").exists():
            previous = json.loads((run_dir / "run_manifest.json").read_text())
            if not previous["config"].get("smoke_test"):
                parser.error("--smoke cannot reuse a formal experiment directory")
        from ablation.debug.smoke import prepare_training
        prepare_training(original_config, run_dir)
    source_files = sorted((ROOT / "ablation").glob("*.py")) + sorted((ROOT / "ablation").glob("*.sh"))
    source_files += [ROOT / p for p in (
        "llava/train/train.py", "llava/model/llava_arch.py", "llava/model/multimodal_projector/memory_manager.py",
        "llava/model/multimodal_projector/projector_FSTW_PEMF.py", "eval_utils/vad/eval_reactvau_detection_single_frame.py",
        "vad/input_single_frame.py", "vad/get_prompt_single_frame.py", "scripts/deepspeed/zero1.json",
    )]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_files if path.name != "config.local.sh"}
    manifest_path = run_dir / "run_manifest.json"
    source_upgrade = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != config:
            raise ValueError("Configuration changed; use the original configuration or a new run directory")
        source_upgrade = validate_sources(manifest["source_sha256"], hashes)
        if source_upgrade:
            print(f"Applying recorded diagnostic source upgrade: {source_upgrade}; original manifest preserved", flush=True)
    elif not training:
        raise FileNotFoundError(manifest_path)
    coverage = preflight(config, training, args.datasets if args.stage != "train" else [])
    provenance = input_fingerprints(config, training)
    if manifest_path.exists() and any(manifest["input_sha256"].get(key) != value for key, value in provenance.items()):
        raise ValueError("Model/training inputs changed; cached scores/checkpoints cannot be mixed")
    if training:
        if not manifest_path.exists():
            write_json(manifest_path, {"created_utc": attempt, "config": config, "source_sha256": hashes,
                                      "input_sha256": provenance, "coverage": coverage})
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if config["deterministic"]:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for variant in args.variants:
        folder = run_dir / variant
        slow = folder / "slow"
        metadata = {"specification": specification(variant), "fast_adapter": config["fast_adapter"],
                    "pg_cache": config["pg_cache"], "slow_base": config["slow_base"], "seed": config["seed"],
                    "run_manifest": str(manifest_path)}
        if args.smoke:
            metadata["smoke_test"] = True
        if training:
            metadata_path = slow / "memory_ablation.json"
            if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
                raise ValueError(f"Training checkpoint belongs to a different experiment: {slow}")
            if slow.exists() and not metadata_path.exists() and any(slow.iterdir()):
                raise ValueError(f"Unrecognized existing checkpoint directory: {slow}")
            write_json(metadata_path, metadata)
            # JSON scalar quoting is valid YAML and protects paths with spaces/#/colon.
            yaml = ("datasets:\n  - json_path: " + json.dumps(config["train_json"]) +
                    "\n    data_root: " + json.dumps(config["video_root"]) +
                    "\n    sampling_strategy: all\n    media_type: video\n    video_read_type: decord\n" +
                    "pg_scores_path: " + json.dumps(config["pg_cache"]) + "\n")
            (folder / "train_data.yaml").write_text(yaml)
            complete = slow / "training_complete.json"
            if not complete.exists():
                command = training_command(config, variant, folder)
                write_json(folder / "train_command.json", command)
                execute_training(command, folder, env, attempt, source_upgrade)
                validate_checkpoint(slow)
                write_json(complete, {"completed_utc": timestamp(), **metadata})
            else:
                validate_checkpoint(slow)
                print(f"Skipping completed training: {variant}", flush=True)
            if args.smoke:
                from ablation.debug.smoke import check_training
                result = check_training(folder, variant)
                write_json(run_dir / f"smoke_{variant}.json", result)
        if args.stage in ("all", "eval"):
            validate_checkpoint(slow)
            if json.loads((slow / "memory_ablation.json").read_text()) != metadata:
                raise ValueError(f"Evaluation checkpoint belongs to a different experiment: {slow}")
            if not (slow / "training_complete.json").is_file():
                raise ValueError(f"Training did not complete: {slow}")
            for dataset in args.datasets:
                command = evaluation_command(config, variant, dataset, folder, attempt)
                write_json(folder / "vad" / dataset / attempt / "command.json", command)
                execute(command, folder / f"logs/eval_{dataset}_{attempt}.log", env)
    if args.stage in ("all", "eval"):
        from ablation.summarize import collect
        collect(run_dir)
    if args.smoke:
        write_json(run_dir / "smoke_report.json", {
            "status": "passed", "purpose": "smoke_only_not_benchmark", "entrypoint": "ablation/run.sh",
            "variants": {variant: json.loads((run_dir / f"smoke_{variant}.json").read_text())
                         for variant in args.variants},
        })
    print(f"Artifacts: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
