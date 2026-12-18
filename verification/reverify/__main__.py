"""Replay Slow verification policies on single-frame Full logs."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path

from verification.analysis.evaluate import evaluate
from verification.analysis.records import load_attempt, resolve_input
from verification.analysis.replay import Policy
from .budget import budget_results, lock_settings
from .cache import Features, fingerprints
from .gates import Gate, HeadDistances, Reverify, select_heads, sweep
from .heads import rank_heads
from .metrics import EventMetrics, lag_rows
from .report import write_report


def validate_args(args):
    if args.pilot_split and any((args.validation, args.calibration, args.validation_features,
                                 args.calibration_features)):
        raise ValueError("--pilot-split cannot be combined with independent logs or caches")
    if not args.pilot_split:
        if len({bool(args.calibration), bool(args.calibration_features), bool(args.features)}) != 1:
            raise ValueError("use --features with --calibration and --calibration-features, or --pilot-split")
        if bool(args.validation_features) != bool(args.features and args.validation):
            raise ValueError("--validation-features requires both --validation and --features, and vice versa")
    for values in (args.seeds, args.lags, args.budgets, args.thresholds):
        if len(values) != len(set(values)):
            raise ValueError("duplicate seeds or grid values")
    if min(args.seeds) < 0 or min(args.lags) < 1 or args.top_k < 1:
        raise ValueError("nonnegative seeds, positive lags and top-k required")
    if not all(0 < t <= 2 for t in args.thresholds) or not all(0 < b <= 1 for b in args.budgets):
        raise ValueError("head thresholds must be in (0, 2] and budgets in (0, 1]")
    if not 0 <= args.slow_threshold <= 1:
        raise ValueError("slow threshold must be in [0, 1]")


def pilot_split(videos, seed):
    # Keep identical test videos with and without head features.
    ordered = sorted(videos, key=lambda v: hashlib.sha256(f"{seed}:{v.key}".encode()).digest())
    n = len(ordered) // 5
    if not n:
        raise ValueError("pilot requires at least 5 videos")
    return dict(calibration=ordered[:n], validation=ordered[n:2 * n], test=ordered[2 * n:])


def check_disjoint(splits):
    seen = set()
    for role, videos in splits.items():
        for v in videos:
            ids = {name.replace("\\", "/").split("/")[-1].casefold() for name in (v.key, v.video_name)}
            if ids & seen:
                raise ValueError(f"overlapping or duplicate video in {role}: {v.key}")
            seen.update(ids)


def load_splits(args):
    splits, features, inputs = {}, {}, {}
    summary = None
    for role, path, cache in (("test", args.input, args.features),
                              ("validation", args.validation, args.validation_features),
                              ("calibration", args.calibration, args.calibration_features)):
        if role != "test" and path is None:
            continue
        directory = resolve_input(path)
        current, videos = load_attempt(directory)
        # Check the complete attempt before selecting any pilot subset.
        evaluate(current, videos, [Policy("full"), Policy("fast")], 42, args.slow_threshold)
        if summary is None:
            summary = current
        for field in ("dataset", "fusion_alpha", "anomaly_threshold", "online_smooth_alpha",
                      "online_smooth_beta", "paligemma_prompt", "sf_prompt_template",
                      "enable_memory_enhancement", "enable_rt_anomaly", "pool_threshold"):
            if current.get(field) != summary.get(field):
                raise ValueError(f"incompatible {field} in {role}")
        inputs[role] = fingerprints(directory)
        splits[role] = videos
        if cache:
            features[role] = Features(cache, directory, videos)
            if features[role].layout != features["test"].layout:
                raise ValueError(f"incompatible Fast feature layout or model in {role}")
    if args.pilot_split:
        splits = pilot_split(splits["test"], args.split_seed)
        if args.features:
            features = dict.fromkeys(splits, features["test"])
    check_disjoint(splits)
    return summary, splits, features, inputs


def setting(rule):
    return rule.setting if isinstance(rule, Gate) else str(rule.value)


def score(args, summary, videos, rules, features, groups):
    distances = HeadDistances(features, groups, args.max_age) if groups else None
    gate = Reverify(args.slow_threshold, args.max_age, args.ratio, distances)
    triggers = sum(int(v.triggered.sum()) for v in videos)
    rows = evaluate(dict(summary, total_triggers=triggers), videos, rules, args.seeds[0],
                    args.slow_threshold, replay_fn=gate, check_baseline=not args.pilot_split,
                    observer_factory=lambda: EventMetrics(args.alarm_threshold, args.short_seconds))
    for rule, row in zip(rules, rows):
        row.update(setting=setting(rule), seed=getattr(rule, "seed", None))
    return rows


def run(args):
    validate_args(args)
    output = args.output or Path("verification/reports") / datetime.now().strftime("reverify_%Y%m%d_%H%M%S_%f")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"output must be new or empty: {output}")
    summary, splits, features, inputs = load_splits(args)
    ranking, groups = [], {}
    if features:
        ranking = rank_heads(splits["calibration"], features["calibration"], args.lags, args.slow_threshold)
        groups = select_heads(ranking, args.top_k, args.seeds)
        for row in ranking:
            row["layer"], row["head_in_layer"] = divmod(row["head"], features["test"].layout["heads_per_layer"])

    rules = sweep(summary["anomaly_threshold"], args.seeds, args.thresholds, bool(features))
    locks, validation = [], []
    if "validation" in splits:
        validation = score(args, summary, splits["validation"], rules, features.get("validation"), groups)
        locks = lock_settings(validation, args.budgets)
        selected = {(r["kind"], r["setting"]) for r in locks}
        rules = [r for r in rules if r.kind in ("full", "fast", "first") or (r.kind, setting(r)) in selected]
    test = splits["test"]
    rows = score(args, summary, test, rules, features.get("test"), groups)
    lags = lag_rows(test, args.lags, args.slow_threshold)
    meta = dict(dataset=summary["dataset"], inputs=inputs, pilot=args.pilot_split,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                splits={role: [v.key for v in videos] for role, videos in splits.items()},
                selected_heads=groups, layout=features["test"].layout if features else None)
    write_report(output, meta, lags, ranking, validation, rows, budget_results(locks, rows))
    print(f"Evaluated {len(rows)} policies on {len(test)} videos. Report: {output / 'report.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", type=Path, help="Full test log directory (default UCF Full)")
    parser.add_argument("--features", type=Path, help="Fast head cache for --input")
    parser.add_argument("--calibration", type=Path, help="separate Full logs used only for ranking heads")
    parser.add_argument("--calibration-features", type=Path)
    parser.add_argument("--validation", type=Path, help="separate Full logs for budget selection")
    parser.add_argument("--validation-features", type=Path)
    parser.add_argument("--pilot-split", action="store_true", help="split a single log by video for exploration")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=8, help="heads per group")
    parser.add_argument("--max-age", type=int, default=10, help="force renewal at this age for RSV and fixed AV")
    parser.add_argument("--ratio", type=float, default=2.5, help="relative drift threshold")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[.001, .005, .01, .025, .05, .1, .2, .4, .8],
                        help="absolute AV cosine distance thresholds")
    parser.add_argument("--lags", type=int, nargs="+", default=[1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50])
    parser.add_argument("--budgets", type=float, nargs="+", default=[.05, .10, .15, .20, .25])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--slow-threshold", type=float, default=.5)
    parser.add_argument("--alarm-threshold", type=float, default=.5)
    parser.add_argument("--short-seconds", type=float, default=5.)
    parser.add_argument("--output", type=Path, help="new or empty directory")
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
