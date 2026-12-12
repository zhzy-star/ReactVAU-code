"""Local MemoryManager replacement; the production implementation is untouched."""

import json
from pathlib import Path

import torch

from llava.model.multimodal_projector.memory_manager import MemoryManager

from ablation.variants import VARIANTS, specification


def install(variant):
    """Replace only the projector's training reference, returning the eval class.

    History continues to migrate Now -> SFTW -> PEMF in every experiment.
    Dropping a timeline readout must not change the other history branches.
    Pool writes and its textual statistics are disabled together in wo_pool;
    anomaly scores still reach APS through update_with_anomaly_score().
    """
    from llava.model.multimodal_projector import projector_FSTW_PEMF

    enabled = VARIANTS[variant]
    audit = {
        "memory_reads": 0,
        "empty_reads": 0,
        "available_tokens": dict.fromkeys(enabled, 0),
        "retained_tokens": dict.fromkeys(enabled, 0),
        "nonempty_reads": dict.fromkeys(enabled, 0),
    }

    class AblationMemoryManager(MemoryManager):
        def __init__(self, *args, **kwargs):
            if not enabled["pool"]:
                kwargs["anomaly_pool_max_size"] = 0
            super().__init__(*args, **kwargs)

        def update_anomaly_pool(self, frame_features, pg_score):
            if enabled["pool"]:
                return super().update_anomaly_pool(frame_features, pg_score)

        def get_memory_tokens(self, rt_anomaly_tokens=None, include_now=True):
            # wo_current never reads dense RT frames, even if a caller supplies them.
            if not enabled["current"]:
                rt_anomaly_tokens = None
            tokens = super().get_memory_tokens(rt_anomaly_tokens, include_now)
            lengths = {
                "pemf": sum(t.numel() // self.hidden_size for t in self.memory_long),
                "sftw": sum(t.numel() // self.hidden_size for t in self.memory_short),
                "pool": sum(t.numel() // self.hidden_size for t in self.anomaly_pool),
            }
            lengths["current"] = tokens.shape[1] - sum(lengths.values())
            if lengths["current"] < 0:
                raise RuntimeError("Memory layout differs from [PEMF][SFTW][Pool][Current]")
            selected = []
            offset = 0
            for branch, size in lengths.items():
                audit["available_tokens"][branch] += size
                audit["nonempty_reads"][branch] += int(size > 0)
                if enabled[branch]:
                    selected.append(tokens[:, offset:offset + size, :])
                    audit["retained_tokens"][branch] += size
                offset += size
            # Zero-length visual features remove the image placeholder through the
            # existing prepare_inputs_labels_for_LLM path: no synthetic image or
            # forbidden Now fallback, and the query is still evaluated.
            result = torch.cat(selected, dim=1) if selected else tokens[:, :0, :]
            audit["memory_reads"] += 1
            audit["empty_reads"] += int(result.shape[1] == 0)
            return result

    projector_FSTW_PEMF.MemoryManager = AblationMemoryManager
    return AblationMemoryManager, audit


def save_audit(directory, variant, audit, rank):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    payload = {**specification(variant), "rank": rank, **audit}
    destination = path / f"memory_rank{rank}.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
