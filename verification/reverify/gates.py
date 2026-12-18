"""Causal re-verification rules and their controls."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from verification.analysis.replay import Policy, fuse_references, replay
from .heads import cosine_distance


@dataclass(frozen=True)
class Gate:
    kind: str
    value: float
    second: Optional[float] = None
    seed: Optional[int] = None

    @property
    def setting(self):
        return str(self.value) if self.second is None else f"{self.value}_{self.second}"

    @property
    def name(self):
        suffix = "" if self.seed is None else f"_seed{self.seed}"
        return f"{self.kind}_{self.setting}{suffix}"


def select_heads(ranking, k, seeds):
    if not 1 <= k <= len(ranking):
        raise ValueError(f"top-k must be between 1 and {len(ranking)}")
    groups = {}
    for key in ("verification", "anomaly"):
        ordered = sorted(ranking, key=lambda r: (-r[key + "_score"], r["head"]))
        groups[key] = [r["head"] for r in ordered[:k]]
    for seed in seeds:
        ids = np.random.default_rng(seed).choice(len(ranking), k, replace=False)
        groups[f"random_{seed}"] = ids.tolist()
    return groups


def sweep(original, seeds, thresholds, with_heads):
    """Only consider a subset of the original Fast candidates."""
    rules = [Policy("full"), Policy("fast"), Policy("first")]
    rules += [Policy("periodic", k) for k in (2, 3, 4, 5, 8, 10, 20, 50)]
    raised = [x for x in (.4, .45, .5, .55, .6, .65, .7, .8, .9) if x > original]
    rules += [Policy("threshold", t) for t in raised]
    rules += [Gate("random", p, seed=s) for p in (.02, .1, .2, .33, .5, .65, .75) for s in seeds]
    for k, m in ((2, 5), (3, 8), (5, 10), (8, 20), (20, 50)):
        rules.extend([Gate("asymmetric", k, m), Gate("asymmetric", m, k)])
    rules += [Gate("hybrid", t, d) for t in raised if t <= .7 for d in (.05, .1)]
    for d in (.025, .05, .075, .1, .15, .2, .3, .5):
        rules.extend([Policy("delta", d), Gate("fixed_fast", d), Gate("rsv_fast", d)])
    if with_heads:
        for t in thresholds:
            rules.extend([Gate("fixed_verification", t), Gate("rsv_verification", t),
                          Gate("rsv_anomaly", t)])
            rules.extend(Gate("rsv_random", t, seed=s) for s in seeds)
    return rules


class HeadDistances:
    """Compute each past-only lag once, reading the full AV cache once per video."""

    def __init__(self, features, groups, max_age):
        self.features = features
        self.groups = groups
        self.max_age = max_age
        self.tables = {}

    def get(self, key, group):
        if key not in self.tables:
            x = self.features[key]
            n = len(x)
            width = min(n, self.max_age)
            tables = {}
            for name, ids in self.groups.items():
                selected = x[:, ids, :]
                table = np.zeros((n, width), dtype=np.float32)
                for lag in range(1, width):
                    table[lag:, lag] = cosine_distance(selected[lag:], selected[:-lag]).mean(axis=1)
                tables[name] = table
            self.tables[key] = tables
        return self.tables[key][group]


class Reverify:
    def __init__(self, slow_threshold, max_age, ratio, distances=None):
        if max_age < 1 or not np.isfinite(ratio) or ratio < 1:
            raise ValueError("max_age must be positive and ratio must be finite and >= 1")
        self.slow_threshold = slow_threshold
        self.max_age = max_age
        self.ratio = ratio
        self.distances = distances

    def __call__(self, video, policy, fusion_alpha, seed=42):
        if isinstance(policy, Policy):
            return replay(video, policy, fusion_alpha, seed)
        kind, threshold = policy.kind, policy.value
        if kind == "random":
            return replay(video, Policy("random", threshold), fusion_alpha, policy.seed)

        indices = np.flatnonzero(video.triggered)
        reference = np.full(len(video.fast), -1, dtype=np.int64)
        table = None
        if kind not in ("asymmetric", "hybrid", "rsv_fast", "fixed_fast"):
            group = kind.split("_", 1)[1]
            if group == "random":
                group += f"_{policy.seed}"
            table = self.distances.get(video.key, group)

        last = None
        minimum = None
        for row, i in enumerate(indices):
            if kind == "hybrid" and video.fast[i] < threshold:
                last = None  # use Fast directly and cut the run
                continue
            renew = last is None or i != indices[row - 1] + 1
            if not renew:
                age = i - last
                if kind == "asymmetric":
                    positive = video.slow[last] >= self.slow_threshold
                    renew = age >= (policy.second if positive else threshold)
                elif kind == "hybrid":
                    renew = abs(video.fast[i] - video.fast[last]) >= policy.second
                elif age >= self.max_age:
                    renew = True
                else:
                    d = (abs(video.fast[i] - video.fast[last]) if table is None
                         else float(table[row, age]))
                    # Cold start after each real call: no historical floor yet.
                    if kind.startswith("fixed_") or minimum is None:
                        renew = d >= threshold
                    else:
                        renew = d - minimum >= threshold and d >= self.ratio * (minimum + 1e-8)
                    minimum = d if minimum is None else min(minimum, d)
            if renew:
                last, minimum = i, None
            reference[i] = last
        return fuse_references(video, reference, fusion_alpha)
