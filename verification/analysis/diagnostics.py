"""Query-level diagnostics on the original Slow calls, before any replay."""

import numpy as np


RUN_FIELDS = ("video", "start", "end", "length")
PAIR_FIELDS = ("video", "start", "query", "delta_prev", "delta_first", "flip_prev", "flip_first")
CASE_FIELDS = ("video", "start", "query", "fast", "slow", "gt", "case", "streak")


def _fraction(n, total):
    return n / total if total else None


def _run_stats(runs):
    lengths = [row["length"] for row in runs]
    triggers = sum(lengths)
    return {
        "count": len(runs),
        "triggers": triggers,
        "repeat_fraction": _fraction(triggers - len(runs), triggers),
        "mean": _fraction(triggers, len(runs)),
        "median": float(np.median(lengths)) if lengths else None,
        "p90": float(np.percentile(lengths, 90)) if lengths else None,
        "p95": float(np.percentile(lengths, 95)) if lengths else None,
        "max": max(lengths, default=None),
        # Trigger-weighted: a run of length k contributes all k queries.
        "coverage_ge": {
            str(k): _fraction(sum(n for n in lengths if n >= k), triggers)
            for k in (3, 5, 10)
        },
    }


def _stability(pairs, reference):
    deltas = [row[f"delta_{reference}"] for row in pairs]
    flips = sum(row[f"flip_{reference}"] for row in pairs)
    return {
        "count": len(pairs),
        "mean_delta": _fraction(sum(deltas), len(pairs)),
        "fraction_lt": {
            str(t): _fraction(sum(d < t for d in deltas), len(pairs))
            for t in (0.01, 0.05, 0.1, 0.2)
        },
        "flips": flips,
        "flip_fraction": _fraction(flips, len(pairs)),
        "agreement_fraction": _fraction(len(pairs) - flips, len(pairs)),
    }


def _case_stats(cases, label):
    lengths = [row["streak"] for row in cases if row["case"] == label]
    streaks = lengths.count(1)
    repeats = len(lengths) - streaks
    return {
        "count": len(lengths),
        "fraction": _fraction(len(lengths), len(cases)),
        "streaks": streaks,
        "repeats": repeats,
        "repeat_fraction": _fraction(repeats, len(lengths)),
        "max_streak": max(lengths, default=0),
    }


def analyze(videos, slow_threshold=0.5):
    """Return summary, contiguous runs, score comparisons and triggered queries.

    Query indices are zero-based, with inclusive run endpoints. The class is
    Slow vs. the label at the last sampled frame (A/B/C/D = TP/TN/FP/FN).
    Only consecutive triggers of the same class extend its streak.
    """
    if not 0 <= slow_threshold <= 1:
        raise ValueError("slow_threshold must be in [0, 1]")
    slow_threshold = float(slow_threshold)
    runs, pairs, cases = [], [], []
    for v in videos:
        # Padding closes both edge runs and isolates every video.
        mask = np.asarray(v.triggered, dtype=bool)
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2).tolist():
            runs.append(dict(video=v.key, start=start, end=stop - 1, length=stop - start))
            streak = 0
            previous = None
            first = float(v.slow[start])
            for i in range(start, stop):
                slow = float(v.slow[i])
                gt = bool(v.gt[i])
                positive = slow >= slow_threshold
                if positive:
                    label = "A" if gt else "C"
                else:
                    label = "D" if gt else "B"
                streak = streak + 1 if previous == label else 1
                previous = label
                cases.append(dict(video=v.key, start=start, query=i, fast=float(v.fast[i]),
                                  slow=slow, gt=int(gt), case=label, streak=streak))
                if i > start:
                    prev = float(v.slow[i - 1])
                    pairs.append(dict(
                        video=v.key, start=start, query=i,
                        delta_prev=abs(slow - prev), delta_first=abs(slow - first),
                        flip_prev=positive != (prev >= slow_threshold),
                        flip_first=positive != (first >= slow_threshold),
                    ))
    stats = {
        "slow_threshold": slow_threshold,
        "runs": _run_stats(runs),
        "stability": {ref: _stability(pairs, ref) for ref in ("prev", "first")},
        "cases": {label: _case_stats(cases, label) for label in "ABCD"},
    }
    return stats, runs, pairs, cases
