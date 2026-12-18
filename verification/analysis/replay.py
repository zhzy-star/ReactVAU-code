"""Causal replay of policies that only remove logged Slow calls."""

from dataclasses import dataclass
import math
import random

import numpy as np


@dataclass(frozen=True)
class Policy:
    kind: str
    value: float = 0

    def __post_init__(self):
        if self.kind == "periodic":
            if not math.isfinite(self.value) or self.value < 1 or int(self.value) != self.value:
                raise ValueError("periodic K must be a positive integer")
        elif self.kind in ("threshold", "random", "delta"):
            if not 0 <= self.value <= 1:
                raise ValueError(f"{self.kind} must be in [0, 1]")
        elif self.kind not in ("fast", "full", "first") or self.value != 0:
            raise ValueError(f"Invalid policy: {self.kind} ({self.value})")

    @property
    def name(self):
        if self.kind in ("fast", "full", "first"):
            return self.kind
        value = int(self.value) if self.kind == "periodic" else float(self.value)
        return f"{self.kind}_{value}"


def replay(video, policy, fusion_alpha, seed=42):
    """Return raw scores, call/reuse masks and zero-based Slow source (-1 for Fast).

    Decisions only use Fast observations and the most recent real call in
    the current trigger run. Random retention applies after the forced first
    call. Threshold skips use Fast directly and do not carry over a decision.
    """
    if not 0 <= fusion_alpha < 1:
        raise ValueError("Weighted replay requires a Fast weight in [0, 1)")
    kind, value = policy.kind, policy.value
    reference = np.full(len(video.fast), -1, dtype=np.int64)
    if kind == "full":
        reference[video.triggered] = np.flatnonzero(video.triggered)
    elif kind == "threshold":
        keep = video.triggered & (video.fast >= value)
        reference[keep] = np.flatnonzero(keep)
    elif kind != "fast":
        # A private stream per video makes results independent of rank/order.
        rng = random.Random(f"{seed}:{video.key}") if kind == "random" else None
        last = -1
        for i, triggered in enumerate(video.triggered):
            if not triggered:
                last = -1
                continue
            if (last < 0
                    or (kind == "periodic" and i - last >= value)
                    or (kind == "delta" and abs(video.fast[i] - video.fast[last]) >= value)
                    or (kind == "random" and rng.random() < value)):
                last = i
            reference[i] = last

    return fuse_references(video, reference, fusion_alpha)


def fuse_references(video, reference, fusion_alpha):
    """Resolve -1 (Fast), self (new call) or an earlier actual Slow call."""
    indices = np.arange(len(video.fast))
    called = reference == indices
    if (np.any(reference < -1) or np.any(reference > indices)
            or np.any((reference >= 0) & ~video.triggered)
            or not called[reference[reference >= 0]].all()):
        raise ValueError("reference must point to an actual, causal Slow call")
    reused = (reference >= 0) & ~called
    scores = video.fast.astype(float, copy=True)
    # Preserve exact logged scores on real calls, including ties in AUC/AP.
    scores[called] = video.fused[called]
    scores[reused] = (fusion_alpha * video.fast[reused]
                      + (1 - fusion_alpha) * video.slow[reference[reused]])
    return scores, called, reused, reference
