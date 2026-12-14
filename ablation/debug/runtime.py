"""Shared normal-training diagnostics and a bounded legacy source upgrade."""

from pathlib import Path

# Only these exact before/after pairs may resume an experiment recorded before
# diagnostics were integrated. Other source, config and input checks still apply.
DIAGNOSTIC_SOURCE_UPGRADE = {
    "ablation/run.py": (
        "0daac9f4bb43e37d10cc5a83769b2e7e08c27f17ca986b9451eb546e49285fe0",
        "0b36c6fb9568cc8bae9a457bbeba7eaddbf66fb3408842ab249107a6df0aede9",
    ),
    "ablation/train.py": (
        "3f157bf6950ab1e0d048a997ecb723252672d55c72e4fca577ef42fc21d5bff1",
        "b76e9921b9e12c5dd2689454d44a127e2d66f8fb77f96b80fdb174599a2bd91b",
    ),
}


def validate_sources(recorded, current):
    if recorded.keys() != current.keys():
        raise ValueError("Experiment source file set changed; use a new run directory")
    changed = [name for name in current if recorded[name] != current[name]]
    for name in changed:
        if (recorded[name], current[name]) != DIAGNOSTIC_SOURCE_UPGRADE.get(name):
            raise ValueError(f"Experiment source changed outside the diagnostic upgrade: {name}")
    return changed


def training_environment(environ, cuda_sync=True, memory_log=True):
    env = dict(environ)
    env.update(CUDA_LAUNCH_BLOCKING="1" if cuda_sync else "0",
               ABLAT_CUDA_MEMORY_LOG="1" if memory_log else "0",
               PYTHONFAULTHANDLER="1", TORCH_SHOW_CPP_STACKTRACES="1")
    return env


def execute_training(command, folder, env, attempt, source_upgrade=()):
    from ablation.run import ROOT, digest, execute, write_json
    from ablation.debug.resume import validate_checkpoint
    from transformers.trainer_utils import get_last_checkpoint

    checkpoint = get_last_checkpoint(str(folder / "slow"))
    # Check every optimizer/RNG shard before launching any worker. The worker
    # also checks Trainer, DeepSpeed and scheduler steps after actual restore.
    resume_state = validate_checkpoint(Path(checkpoint), 4) if checkpoint else None
    directory = folder / "diagnostics" / f"train_{attempt}"
    directory.mkdir(parents=True, exist_ok=False)
    child_env = dict(env, ABLAT_DIAGNOSTIC_DIR=str(directory))
    script_index = command.index(str(ROOT / "ablation/train.py"))
    launched = [*command[:script_index], "--log-dir", str(directory / "torchrun"),
                "--tee", "3", *command[script_index:]]
    write_json(directory / "runtime_manifest.json", {
        "command": launched, "original_command": command,
        "original_manifest_sha256": digest(folder.parent / "run_manifest.json"),
        "checkpoint": checkpoint, "resume_state": resume_state,
        "source_upgrade": list(source_upgrade),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                          sorted((ROOT / "ablation").glob("*.py")) +
                          sorted((ROOT / "ablation/debug").glob("*.py"))},
        "environment": {k: child_env.get(k) for k in (
            "CUDA_VISIBLE_DEVICES", "BNB_CUDA_VERSION", "CUDA_HOME", "LD_LIBRARY_PATH",
            "CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "PYTHONFAULTHANDLER",
            "TORCH_SHOW_CPP_STACKTRACES", "ABLAT_CUDA_MEMORY_LOG", "PYTORCH_CUDA_ALLOC_CONF")},
    })
    print(f"Diagnostics: {directory}\nCUDA_LAUNCH_BLOCKING={env['CUDA_LAUNCH_BLOCKING']}; "
          f"CUDA memory logging={env['ABLAT_CUDA_MEMORY_LOG'] == '1'}; "
          f"resume checkpoint={checkpoint or 'none (fresh training)'}", flush=True)
    try:
        execute(launched, folder / "logs/train.log", child_env)
        write_json(directory / "result.json", {"status": "completed"})
    except BaseException as exc:
        write_json(directory / "result.json", {"status": "failed", "error": str(exc)})
        raise
