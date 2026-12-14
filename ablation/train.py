"""torchrun entry point: install memory selection, then use the existing trainer."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ablation.variants import VARIANTS, specification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-variant", choices=VARIANTS, required=True)
    parser.add_argument("--ablation-audit-dir", required=True)
    parser.add_argument("--ablation-seed", type=int, required=True)
    parser.add_argument("--ablation-smoke", action="store_true",
                        help="Audit real distributed optimizer updates for smoke tests")
    args, training_args = parser.parse_known_args()

    if os.environ.get("ABLAT_DIAGNOSTIC_DIR"):
        from ablation.debug.diagnostics import event, install as install_diagnostics
        event("worker_entry", cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING"),
              cuda_memory_logging=os.environ.get("ABLAT_CUDA_MEMORY_LOG") == "1")
        install_diagnostics()

    from transformers import set_seed
    from ablation.memory import install, save_audit

    # Seed BEFORE model/projector/LoRA construction, not just Trainer.train().
    set_seed(args.ablation_seed)
    _, audit = install(args.ablation_variant)
    from llava.dist_utils import init_distributed_mode
    from llava.train.train import train
    if args.ablation_smoke:
        from ablation.smoke_checks import install_training_audit
        install_training_audit(args.ablation_audit_dir)

    sys.argv = [sys.argv[0], *training_args]
    init_distributed_mode()
    rank = int(os.environ.get("RANK", "0"))
    try:
        train()
        if rank == 0:
            output = Path(training_args[training_args.index("--output_dir") + 1])
            config_path = output / "config.json"
            config = json.loads(config_path.read_text())
            config["memory_ablation"] = specification(args.ablation_variant)
            config_path.write_text(json.dumps(config, indent=2) + "\n")
    finally:
        save_audit(args.ablation_audit_dir, args.ablation_variant, audit, rank)
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
