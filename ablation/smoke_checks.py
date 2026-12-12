"""GPU memory invariants and real Trainer update audits for explicit smoke runs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist


def install_training_audit(directory):
    from transformers import TrainerCallback
    import llava.train.train as training

    class UpdateAudit(TrainerCallback):
        def __init__(self):
            self.initial = {}
            self.losses = []

        @staticmethod
        def fingerprints(model):
            selected = {}
            for name, param in model.named_parameters():
                group = "lora" if "lora_B" in name else "projector" if "mm_projector.mlp" in name else None
                if group and group not in selected and param.requires_grad:
                    values = param.detach().flatten()[:4096].float().cpu().contiguous()
                    if not torch.isfinite(values).all():
                        raise AssertionError(f"Nonfinite trained parameter: {name}")
                    selected[group] = {"name": name, "sha256": hashlib.sha256(values.numpy().tobytes()).hexdigest()}
            if set(selected) != {"lora", "projector"}:
                raise AssertionError(f"Missing trainable parameter groups: {selected}")
            return selected

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self.initial = self.fingerprints(model)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                if not math.isfinite(logs["loss"]) or logs["loss"] <= 0:
                    raise AssertionError(f"Invalid training loss: {logs}")
                self.losses.append(logs["loss"])

        def on_train_end(self, args, state, control, model=None, **kwargs):
            final = self.fingerprints(model)
            assert self.losses and state.global_step >= 2, (self.losses, state.global_step)
            assert all(final[group]["sha256"] != self.initial[group]["sha256"] for group in final), "No optimizer update"
            ranks = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, final)
            assert all(value == ranks[0] for value in ranks), "Trained weights differ across ranks"
            rank = dist.get_rank()
            assert torch.cuda.current_device() == int(os.environ["LOCAL_RANK"])
            payload = {"status": "passed", "rank": rank, "world_size": dist.get_world_size(),
                       "device": torch.cuda.current_device(), "global_step": state.global_step,
                       "finite_losses": self.losses, "initial": self.initial, "final": final,
                       "synchronized_parameters": True, "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2}
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            (path / f"training_rank{rank}.json").write_text(json.dumps(payload, indent=2) + "\n")

    original = training.LLaVATrainer

    class AuditedTrainer(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(UpdateAudit())

    training.LLaVATrainer = AuditedTrainer


def memory_checks(output):
    from ablation.memory import install, save_audit
    from ablation.variants import VARIANTS
    from llava.model.multimodal_projector.memory_manager import MemoryManager

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.cuda.set_device(local_rank)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl")
    torch.manual_seed(2026)
    frames = torch.randn(52, 729, 16, device=f"cuda:{local_rank}")
    rt = torch.randn(4, 729, 16, device=frames.device)
    kwargs = dict(hidden_size=16, num_attention_heads=1, st_memory_windows=[1, 12],
                  st_memory_tokens=[729, 128], event_split_window=4,
                  long_memory_tokens_per_frame=64, long_memory_tokens_quota=2048)
    results = {}
    try:
        for variant, enabled in VARIANTS.items():
            memory_class, audit = install(variant)
            manager = memory_class(**kwargs)
            reference = MemoryManager(**kwargs)
            for index, frame in enumerate(frames):
                score = 0.8 if index % 2 == 0 else 0.2
                for instance in (manager, reference):
                    instance.update_with_anomaly_score(frame, score)
                    if score >= 0.6:
                        instance.update_anomaly_pool(frame, score)
            assert manager.memory_long and manager.memory_short and manager.memory_now
            assert bool(manager.anomaly_pool) == enabled["pool"]
            assert manager.aps_weight == reference.aps_weight > 0
            assert manager.get_anomaly_context()["context_str"] == (reference.get_anomaly_context()["context_str"] if enabled["pool"] else "")
            for name in ("memory_now", "memory_short", "memory_long"):
                for actual, expected in zip(getattr(manager, name), getattr(reference, name)):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for mode in ("training_now", "eval_rt"):
                current = rt if mode == "eval_rt" else None
                full = reference.get_memory_tokens(rt_anomaly_tokens=current)
                lengths = [sum(t.numel() // 16 for t in reference.memory_long),
                           sum(t.numel() // 16 for t in reference.memory_short),
                           sum(t.numel() // 16 for t in reference.anomaly_pool)]
                lengths.append(full.shape[1] - sum(lengths))
                parts = list(full.split(lengths, dim=1))
                expected = torch.cat([part for part, keep in zip(parts, enabled.values()) if keep], dim=1)
                actual = manager.get_memory_tokens(rt_anomaly_tokens=current)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if variant == "wo_current":
                manager.reset()
                manager.update_with_anomaly_score(frames[0], 0.2)
                assert manager.get_memory_tokens(rt_anomaly_tokens=rt).shape == (1, 0, 16)
            save_audit(output / variant, variant, audit, rank)
            results[variant] = "passed"
        dist.barrier()
        (output / f"checks_rank{rank}.json").write_text(json.dumps({"rank": rank, "status": "passed", "variants": results}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    memory_checks(parser.parse_args().output)
