"""torchrun entry point for full-split single-frame VAD memory ablations."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval_utils/vad")]

from ablation.variants import VARIANTS, specification


def argument_value(arguments, flag):
    return arguments[arguments.index(flag) + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-variant", choices=VARIANTS, required=True)
    parser.add_argument("--ablation-audit-dir", required=True)
    parser.add_argument("--ablation-smoke", action="store_true",
                        help="Explicit fixture/test mode; results are not benchmark metrics")
    args, evaluation_args = parser.parse_known_args()
    variant = args.ablation_variant
    checkpoint = Path(argument_value(evaluation_args, "--streamforest-model-path"))
    metadata = json.loads((checkpoint / "memory_ablation.json").read_text())
    if metadata.get("smoke_test") and not args.ablation_smoke:
        raise ValueError("A smoke-only checkpoint cannot be used for a benchmark evaluation")
    if metadata["specification"] != specification(variant):
        raise ValueError("Evaluation memory variant differs from the trained checkpoint")
    if Path(metadata["fast_adapter"]).resolve() != Path(
        argument_value(evaluation_args, "--paligemma-lora-path")
    ).resolve():
        raise ValueError("Evaluation Fast adapter differs from the training PG cache")
    if Path(metadata["slow_base"]).resolve() != Path(
        argument_value(evaluation_args, "--streamforest-model-base")
    ).resolve():
        raise ValueError("Evaluation Slow backbone differs from the training initial backbone")
    if "--test-mode" in evaluation_args and not args.ablation_smoke:
        raise ValueError("This entry point is for full-split VAD; smoke tests are not enabled")
    if "--enable-memory-enhancement" not in evaluation_args:
        raise ValueError("Keep APS enabled; Pool is independently controlled by the variant")
    if not VARIANTS[variant]["current"] and "--enable-rt-anomaly" in evaluation_args:
        raise ValueError("wo_current must not encode RT-Anomaly or fall back to Now")

    from ablation.memory import install, save_audit
    from transformers import set_seed
    set_seed(metadata["seed"])
    memory_class, audit = install(variant)
    from eval_utils.vad import eval_reactvau_detection_single_frame as evaluator

    evaluator.MemoryManager = memory_class
    output_root = Path(argument_value(evaluation_args, "--output-path"))
    previous = set(output_root.glob("reactvau-*/summary.json"))
    sys.argv = [sys.argv[0], *evaluation_args]
    rank = int(os.environ.get("RANK", "0"))
    # The existing evaluator destroys its process group before main() returns.
    # Persist each video's audit before its prediction shard/barrier, including
    # zero-read files for empty ranks. Atomic writes avoid concurrent readers
    # observing an incomplete JSON during final cleanup.
    original_detector = evaluator.CombinedAnomalyDetector

    class AuditedDetector(original_detector):
        def detect_video(self, *positional, **keyword):
            try:
                return super().detect_video(*positional, **keyword)
            finally:
                save_audit(args.ablation_audit_dir, variant, audit, rank)

    evaluator.CombinedAnomalyDetector = AuditedDetector
    save_audit(args.ablation_audit_dir, variant, audit, rank)
    try:
        evaluator.main()
        save_audit(args.ablation_audit_dir, variant, audit, rank)
        if evaluator.dist.is_initialized():
            evaluator.dist.barrier()
        if rank == 0:
            summaries = set(output_root.glob("reactvau-*/summary.json")) - previous
            if len(summaries) != 1:
                raise RuntimeError("Expected exactly one new VAD summary")
            summary_path = summaries.pop()
            summary = json.loads(summary_path.read_text())
            summary["memory_ablation"] = specification(variant)
            summary["memory_audits"] = [
                json.loads(path.read_text())
                for path in sorted(Path(args.ablation_audit_dir).glob("memory_rank*.json"))
            ]
            if len(summary["memory_audits"]) != int(os.environ.get("WORLD_SIZE", "1")):
                raise RuntimeError("Missing per-rank memory audit")
            summary["training_manifest"] = metadata
            summary["smoke_test"] = args.ablation_smoke
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        save_audit(args.ablation_audit_dir, variant, audit, rank)
        if evaluator.dist.is_initialized():
            evaluator.dist.destroy_process_group()


if __name__ == "__main__":
    main()
