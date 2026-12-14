"""Resume one saved ablation command with opt-in diagnostics, without changing its protocol."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def option(command, name):
    return command[command.index(name) + 1]


def diagnostic_environment(environ, cuda_sync=False, memory_log=False):
    env = dict(environ)
    if cuda_sync:
        env["CUDA_LAUNCH_BLOCKING"] = "1"
    if memory_log:
        env["ABLAT_CUDA_MEMORY_LOG"] = "1"
    return env


def validate_protocol(run_dir, variant, checkpoint):
    from ablation.run import digest, training_command
    from ablation.variants import specification
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    folder = run_dir / variant
    command = json.loads((folder / "train_command.json").read_text())
    if Path(command[command.index("--ablation-variant") - 1]).resolve() != ROOT / "ablation/train.py":
        raise ValueError("Expected the original ablation/train.py entry point")
    if option(command, "--ablation-variant") != variant:
        raise ValueError("Saved command belongs to a different variant")
    if Path(option(command, "--output_dir")).resolve() != folder / "slow":
        raise ValueError("Saved output directory differs from the selected run")
    if checkpoint.parent != folder / "slow" or not checkpoint.name.startswith("checkpoint-"):
        raise ValueError("Checkpoint must be a checkpoint-* directory in this variant's slow/")
    if (folder / "slow/training_complete.json").exists():
        raise ValueError("This variant has already completed training")
    metadata = json.loads((folder / "slow/memory_ablation.json").read_text())
    if metadata["specification"] != specification(variant) or Path(metadata["run_manifest"]).resolve() != manifest_path:
        raise ValueError("Checkpoint metadata differs from the original experiment")
    from ablation.debug.runtime import validate_sources
    validate_sources(manifest["source_sha256"],
                     {filename: digest(ROOT / filename) for filename in manifest["source_sha256"]})
    config = manifest["config"]
    expected_command = training_command(config, variant, folder)
    if command[1:] != expected_command[1:]:
        raise ValueError("Saved training arguments differ from the original protocol")
    expected_yaml = ("datasets:\n  - json_path: " + json.dumps(config["train_json"]) +
                     "\n    data_root: " + json.dumps(config["video_root"]) +
                     "\n    sampling_strategy: all\n    media_type: video\n    video_read_type: decord\n" +
                     "pg_scores_path: " + json.dumps(config["pg_cache"]) + "\n")
    if Path(option(command, "--data_path")).read_text() != expected_yaml:
        raise ValueError("Training data configuration changed")
    # Validate the recorded inputs without reloading the large video annotations.
    adapter = Path(config["fast_adapter"])
    weights = next((adapter / n for n in ("adapter_model.safetensors", "adapter_model.bin")
                    if (adapter / n).is_file()), None)
    inputs = {"fast_adapter_config": adapter / "adapter_config.json", "fast_adapter_weights": weights,
              "slow_base_config": Path(config["slow_base"]) / "config.json",
              "pg_base_config": Path(config["pg_base"]) / "config.json", "pg_vision": Path(config["pg_vision"]),
              "pg_cache": Path(config["pg_cache"]), "train_json": Path(config["train_json"])}
    for name, path in inputs.items():
        if path is None or digest(path) != manifest["input_sha256"][name]:
            raise ValueError(f"Original experiment input changed: {name}")
    return command, manifest, metadata


def validate_checkpoint(checkpoint, world_size):
    import torch
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    step = state["global_step"]
    tag = (checkpoint / "latest").read_text().strip()
    if checkpoint.name != f"checkpoint-{step}" or tag != f"global_step{step}":
        raise ValueError("Checkpoint directory, trainer step and DeepSpeed tag disagree")
    model = torch.load(checkpoint / tag / "mp_rank_00_model_states.pt",
                       map_location="cpu", mmap=True, weights_only=False)
    if model["global_steps"] != step or model["dp_world_size"] != world_size:
        raise ValueError("DeepSpeed step/world size differs from the original training")
    if not model.get("lr_scheduler") or model["lr_scheduler"]["last_epoch"] != step:
        raise ValueError("Missing/inconsistent learning-rate scheduler state")
    if not any("mm_projector" in key for key in model["module"]):
        raise ValueError("DeepSpeed model state does not contain projector weights")
    from safetensors import safe_open
    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        if not list(weights.keys()):
            raise ValueError("Empty LoRA adapter checkpoint")
    for rank in range(world_size):
        rng = torch.load(checkpoint / f"rng_state_{rank}.pth", map_location="cpu", weights_only=False)
        if not {"python", "numpy", "cpu", "cuda"}.issubset(rng):
            raise ValueError(f"Incomplete RNG state for rank {rank}")
        optim = torch.load(checkpoint / tag / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
                           map_location="cpu", mmap=True, weights_only=False)["optimizer_state_dict"]
        if not optim.get("base_optimizer_state") or not optim.get("single_partition_of_fp32_groups"):
            raise ValueError(f"Incomplete optimizer state for rank {rank}")
    return {"global_step": step, "world_size": world_size,
            "scheduler_last_epoch": model["lr_scheduler"]["last_epoch"],
            "last_learning_rate": model["lr_scheduler"].get("_last_lr"),
            "model_and_projector": True, "optimizer_and_rng_all_ranks": True}


def worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args, training_args = parser.parse_known_args(argv)
    from ablation.debug.diagnostics import event, install
    event("worker_entry", checkpoint=str(args.checkpoint),
          cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING"),
          cuda_memory_logging=os.environ.get("ABLAT_CUDA_MEMORY_LOG") == "1")
    try:
        install(args.checkpoint)
        from ablation.train import main as train
        sys.argv = [str(ROOT / "ablation/train.py"), *training_args]
        train()
        event("worker_complete")
    except BaseException:
        import traceback
        event("worker_exception", traceback=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--variant", default="wo_pemf")
    parser.add_argument("--checkpoint", default="checkpoint-4500",
                        help="Checkpoint directory name within the selected variant's slow/")
    parser.add_argument("--check-only", action="store_true", help="Validate all saved states; do not start training")
    parser.add_argument("--cuda-sync", action="store_true", help="Set CUDA_LAUNCH_BLOCKING=1 before importing torch")
    parser.add_argument("--memory-log", action="store_true", help="Record CUDA memory counters and each SigLIP softmax")
    args = parser.parse_args()
    # Set this before validate_checkpoint() or GPU checks import torch. The
    # same settings are inherited by torchrun and all its fresh worker processes.
    os.environ.update(diagnostic_environment(os.environ, args.cuda_sync, args.memory_log))
    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to(ROOT / "ablation/runs"):
        parser.error("--run-dir must be inside ablation/runs/")
    if Path(args.checkpoint).name != args.checkpoint or Path(args.variant).name != args.variant:
        parser.error("--checkpoint and --variant must be directory names")
    folder = run_dir / args.variant
    checkpoint = folder / "slow" / args.checkpoint
    command, manifest, metadata = validate_protocol(run_dir, args.variant, checkpoint)
    report = validate_checkpoint(checkpoint, manifest["config"]["nproc"])
    print(json.dumps({"checkpoint": str(checkpoint), **report,
                      "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING"),
                      "cuda_memory_logging": os.environ.get("ABLAT_CUDA_MEMORY_LOG") == "1"}, indent=2), flush=True)
    if args.check_only:
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != report["world_size"]:
        raise RuntimeError(f"Expose exactly {report['world_size']} GPUs as in the original run")
    # Hold the lock until the child processes finish, including postprocessing.
    with (folder / ".diagnostic_resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(command, manifest, metadata, checkpoint, folder,
               cuda_sync=args.cuda_sync, memory_log=args.memory_log)


def launch(original_command, manifest, metadata, checkpoint, folder, cuda_sync=False, memory_log=False):
    from ablation.run import digest, execute, timestamp, validate_checkpoint as validate_final, write_json
    attempt = timestamp()
    diagnostic_dir = folder / "diagnostics" / f"resume_{attempt}"
    diagnostic_dir.mkdir(parents=True, exist_ok=False)
    script_index = original_command.index(str(ROOT / "ablation/train.py"))
    command = [sys.executable, *original_command[1:script_index],
               "--log-dir", str(diagnostic_dir / "torchrun"), "--tee", "3",
               str(Path(__file__).resolve()), "--worker", "--checkpoint", str(checkpoint),
               *original_command[script_index + 1:]]
    env = diagnostic_environment(os.environ, cuda_sync, memory_log)
    env.update(ABLAT_DIAGNOSTIC_DIR=str(diagnostic_dir), PYTHONFAULTHANDLER="1",
               TORCH_SHOW_CPP_STACKTRACES="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if manifest["config"]["deterministic"]:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    log_path = folder / "logs" / f"train_resume_{attempt}.log"
    write_json(diagnostic_dir / "resume_manifest.json", {
        "checkpoint": str(checkpoint), "command": command, "original_command": original_command,
        "original_manifest_sha256": digest(folder.parent / "run_manifest.json"),
        "diagnostic_source_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        "environment": {k: env.get(k) for k in ("CUDA_VISIBLE_DEVICES", "BNB_CUDA_VERSION", "CUDA_HOME",
                        "LD_LIBRARY_PATH", "CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING",
                        "PYTHONFAULTHANDLER", "TORCH_SHOW_CPP_STACKTRACES", "ABLAT_CUDA_MEMORY_LOG",
                        "PYTORCH_CUDA_ALLOC_CONF")}, "log": str(log_path)})
    print(f"Diagnostics: {diagnostic_dir}\nTraining log: {log_path}", flush=True)
    print(f"CUDA_LAUNCH_BLOCKING={env.get('CUDA_LAUNCH_BLOCKING', 'unset')}; "
          f"CUDA memory logging={env.get('ABLAT_CUDA_MEMORY_LOG') == '1'}; "
          "vision encoding batch size remains 32 frames", flush=True)
    try:
        execute(command, log_path, env)
        validate_final(folder / "slow")
        write_json(folder / "slow/training_complete.json", {"completed_utc": timestamp(), **metadata})
        write_json(diagnostic_dir / "result.json", {"status": "completed"})
    except BaseException as exc:
        write_json(diagnostic_dir / "result.json", {"status": "failed", "error": str(exc)})
        raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2:])
    else:
        main()
