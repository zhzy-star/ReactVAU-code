"""Score the original videos globally after per-video, causal query replay."""

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_utils.vad.detect_utils import OnlineSmoother
from .replay import replay


def frame_metrics(scores, positives, negatives):
    """Exactly reproduce frame expansion, including windows crossing a GT boundary.

    Each query contributes one positive and one negative score weighted by
    the number of corresponding frames. This avoids sorting millions of
    repeated values per strategy and retains the original score ties.
    """
    if not positives.sum() or not negatives.sum():
        raise ValueError("global frame metrics require both positive and negative frames")
    y = np.repeat([1, 0], len(scores))
    weights = np.concatenate([positives, negatives])
    values = np.tile(scores, 2)
    return (float(roc_auc_score(y, values, sample_weight=weights)),
            float(average_precision_score(y, values, sample_weight=weights)))


def _check_baseline(summary, row):
    checks = {"metrics_raw": "raw", "metrics_online_smoothed": "online"}
    if row["kind"] == "fast":
        checks = {"metrics_pg_only": "raw"}
    for key, prefix in checks.items():
        for metric, field in (("roc_auc", "auc"), ("ap", "ap")):
            expected = summary[key][metric]
            actual = row[f"{prefix}_{field}"]
            if not math.isclose(expected, actual, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"{key}.{metric} mismatch: logged {expected}, replay {actual}")


def evaluate(summary, videos, policies, seed, slow_threshold, *,
             replay_fn=replay, observer_factory=None, check_baseline=True):
    """Use withheld Slow outputs and GT for diagnostics only after all decisions."""
    pos = np.concatenate([v.positives for v in videos])
    neg = np.concatenate([v.negatives for v in videos])
    total = summary["total_triggers"]
    smoother = OnlineSmoother(summary["online_smooth_alpha"], summary["online_smooth_beta"])
    if observer_factory:
        full_online = [np.asarray(smoother.smooth_sequence(v.fused)) for v in videos]
    rows = []
    for policy in policies:
        raw, online = [], []
        calls = reuses = flips = new_fn = new_fp = 0
        drift = 0.0
        observer = observer_factory() if observer_factory else None
        for index, v in enumerate(videos):
            scores, called, reused, reference = replay_fn(v, policy, summary["fusion_alpha"], seed)
            raw.append(scores)
            online.append(smoother.smooth_sequence(scores))  # resets at each video
            if observer is not None:
                observer.update(v, np.asarray(online[-1]), full_online[index], called, reused)
            calls += int(called.sum())
            reuses += int(reused.sum())

            current = v.slow[reused]
            cached = v.slow[reference[reused]]
            drift += float(np.abs(current - cached).sum())
            changed = (current >= slow_threshold) != (cached >= slow_threshold)
            flips += int(changed.sum())
            new_fn += int((changed & v.gt[reused] & (cached < slow_threshold)).sum())
            new_fp += int((changed & ~v.gt[reused] & (cached >= slow_threshold)).sum())

        raw_auc, raw_ap = frame_metrics(np.concatenate(raw), pos, neg)
        online_auc, online_ap = frame_metrics(np.concatenate(online), pos, neg)
        row = dict(policy=policy.name, kind=policy.kind, value=policy.value,
                   calls=calls, reused=reuses, skipped_to_fast=total - calls - reuses,
                   slow_rate=calls / len(pos), call_reduction=1 - calls / total if total else None,
                   raw_auc=raw_auc, raw_ap=raw_ap, online_auc=online_auc, online_ap=online_ap,
                   reuse_mean_delta=drift / reuses if reuses else None,
                   reuse_flips=flips, reuse_new_fn=new_fn, reuse_new_fp=new_fp)
        if observer is not None:
            row.update(observer.summary())
        if check_baseline and policy.kind in ("full", "fast"):
            _check_baseline(summary, row)
        rows.append(row)
    full = next(r for r in rows if r["kind"] == "full")
    for row in rows:
        for metric in ("raw_auc", "raw_ap", "online_auc", "online_ap"):
            row[f"delta_{metric}_pp"] = 100 * (row[metric] - full[metric])
    return rows
