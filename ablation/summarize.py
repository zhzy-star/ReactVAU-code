"""Collect the latest complete VAD attempt per variant/dataset into JSON and CSV."""

import argparse
import csv
import json
from pathlib import Path

from ablation.variants import VARIANTS


def collect(run_dir):
    rows = []
    for variant in VARIANTS:
        for dataset in ("ucf-crime", "xd-violence"):
            parent = run_dir / variant / "vad" / dataset
            if not parent.is_dir():
                continue
            # Use the newest attempt even if it failed; never hide a failed retry
            # by silently selecting an older successful result.
            attempts = sorted(path for path in parent.iterdir() if path.is_dir())
            if not attempts:
                continue
            attempt = attempts[-1]
            paths = sorted(attempt.glob("reactvau-*/summary.json"))
            row = {"variant": variant, "dataset": dataset, "attempt": attempt.name}
            if len(paths) != 1:
                rows.append({**row, "status": "missing_summary"})
                continue
            path = paths[0]
            summary = json.loads(path.read_text())
            audits = summary.get("memory_audits", [])
            reads = sum(audit["memory_reads"] for audit in audits)
            tokens = sum(sum(audit["retained_tokens"].values()) for audit in audits)
            failures = summary.get("num_failed_videos", 0)
            selected = summary.get("num_selected_videos", 0)
            processed = summary.get("num_videos", 0)
            verified = summary.get("memory_ablation", {}).get("variant") == variant and len(audits) == 4
            status = "complete" if verified and not failures and selected == processed and processed > 0 else "incomplete"
            row.update({
                "status": status, "summary": str(path), "num_videos": processed,
                "num_failed_videos": failures, "total_queries": summary.get("total_queries"),
                "total_triggers": summary.get("total_triggers"), "world_size": summary.get("world_size"),
                "avg_visual_tokens": tokens / reads if reads else None,
                "empty_visual_reads": sum(audit["empty_reads"] for audit in audits),
                "sf_inference_avg_ms": summary.get("timing", {}).get("sf_inference_avg_ms"),
                "sf_trigger_avg_ms": summary.get("timing", {}).get("sf_trigger_avg_ms"),
            })
            for group in ("metrics_raw", "metrics_online_smoothed", "metrics_pg_only"):
                for key, value in summary.get(group, {}).items():
                    if isinstance(value, (int, float)):
                        row[f"{group}_{key}"] = value
            for branch in ("pemf", "sftw", "pool", "current"):
                row[f"{branch}_available_read_fraction"] = (
                    sum(audit["nonempty_reads"][branch] for audit in audits) / reads if reads else None
                )
            rows.append(row)
    baselines = {row["dataset"]: row for row in rows if row["variant"] == "full" and row["status"] == "complete"}
    for row in rows:
        baseline = baselines.get(row["dataset"])
        if not baseline or row["status"] != "complete":
            continue
        row["same_trigger_counts_as_full"] = all(
            row.get(key) == baseline.get(key) for key in ("num_videos", "total_queries", "total_triggers")
        )
        for key, value in list(row.items()):
            if key.startswith(("metrics_raw_", "metrics_online_smoothed_")) and key in baseline:
                row[f"delta_{key}"] = value - baseline[key]
    report = run_dir / "reports"
    report.mkdir(parents=True, exist_ok=True)
    (report / "vad_comparison.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (report / "vad_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["variant", "dataset", "status"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Collected {len(rows)} results: {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    collect(parser.parse_args().run_dir.resolve())
