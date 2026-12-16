"""Replay the single-frame Full evaluation on CPU, without models or videos."""

import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from .diagnostics import analyze
from .evaluate import evaluate
from .records import load_attempt, resolve_input
from .replay import Policy
from .report import write_report


def policies(args, original):
    thresholds = args.thresholds
    if thresholds is None:
        thresholds = [t for t in (.4, .45, .5, .55, .6, .7, .8, .9) if t > original]
    if any(t < original for t in thresholds):
        raise ValueError(f"thresholds must be >= {original}; earlier Slow scores were never observed")
    result = [Policy("full"), Policy("fast"), Policy("first")]
    for kind, values in (("periodic", args.periods), ("threshold", thresholds),
                         ("random", args.retain), ("delta", args.deltas)):
        result.extend(Policy(kind, v) for v in dict.fromkeys(values))
    return result


def run(args):
    directory = resolve_input(args.input)
    summary, videos = load_attempt(directory)
    sweep = policies(args, summary["anomaly_threshold"])
    output = args.output or (Path("verification/reports") / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"output must be a new or empty directory: {output}")
    stats, runs, pairs, cases = analyze(videos, args.slow_threshold)
    rows = evaluate(summary, videos, sweep, args.seed, args.slow_threshold)
    for field in ("dataset", "num_videos", "total_frames", "total_queries", "total_triggers",
                  "fusion_alpha", "anomaly_threshold", "target_fps", "query_interval",
                  "online_smooth_alpha", "online_smooth_beta"):
        stats[field] = summary[field]
    stats["seed"] = args.seed
    stats["input_sha256"] = {f: sha256((directory / f).read_bytes()).hexdigest()
                             for f in ("summary.json", "video_results.json")}
    print(f"Verified {len(videos)} videos, {stats['total_queries']} queries, "
          f"{stats['total_triggers']} triggers, {len(runs)} runs.")
    print("Policy               Calls    Rate     Raw AUC   Online AUC   Online AP")
    for row in rows:
        print(f"{row['policy']:<19} {row['calls']:6} {row['slow_rate']:7.2%} "
              f"{row['raw_auc']:10.3%} {row['online_auc']:12.3%} {row['online_ap']:11.3%}")
    output.mkdir(parents=True, exist_ok=True)
    write_report(output, stats, runs, pairs, cases, rows, not args.no_plots)
    print(f"Report: {output / 'report.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m verification.analysis", description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", type=Path, help="directory with both JSON files, or omit for UCF Full")
    parser.add_argument("--output", type=Path, help="empty directory, or omit for a timestamped report")
    parser.add_argument("--periods", nargs="+", type=int, default=[2, 3, 4, 5, 8, 10], help="within-run K")
    parser.add_argument("--thresholds", nargs="+", type=float, help="higher Fast thresholds")
    parser.add_argument("--retain", nargs="+", type=float, default=[.2, .33, .5, .75], help="random keep probabilities")
    parser.add_argument("--deltas", nargs="+", type=float, default=[.05, .1, .2, .3], help="absolute Fast changes")
    parser.add_argument("--slow-threshold", type=float, default=.5, help="Slow binary diagnostics only")
    parser.add_argument("--seed", type=int, default=42, help="random replay seed")
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
