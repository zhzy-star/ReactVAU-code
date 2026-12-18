"""Read a single, complete single-frame VAD attempt and recover its Slow calls."""

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from eval_utils.vad.detect_utils import make_gt_labels_from_anno


@dataclass
class Video:
    key: str
    fast: np.ndarray
    fused: np.ndarray
    triggered: np.ndarray
    slow: np.ndarray
    gt: np.ndarray  # Query diagnostics only: label at last sampled frame.
    positives: np.ndarray  # Counts of original frames in each query window.
    negatives: np.ndarray
    video_name: str
    fps: float
    query_frames: np.ndarray
    events: tuple


def resolve_input(path):
    """Default to the exact UCF Full attempt used by the checked-in report."""
    if path is None:
        root = Path(__file__).resolve().parents[2]
        with (root / "ablation/reports/memory_ablation_ucf.csv").open(
                encoding="utf-8-sig", newline="") as f:
            full, = (row for row in csv.DictReader(f) if row["variant"] == "full")
        path = root / full["source"]
    if path.name in ("summary.json", "video_results.json"):
        path = path.parent
    for filename in ("summary.json", "video_results.json"):
        if not (path / filename).is_file():
            raise FileNotFoundError(
                f"Missing {path / filename}. Pass --input pointing to the original "
                "evaluation directory with both JSON files (--save-video-scores).")
    return path


def _probabilities(values, n, field):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (n,) or not np.all((x >= 0) & (x <= 1)):
        raise ValueError(f"expected {n} probabilities in {field}")
    return x


def _video(key, row, summary):
    n = row["n_frames"]
    fps = row["fps"]
    if not isinstance(n, int) or n <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("invalid n_frames or fps")
    step = max(1, int(fps / summary["target_fps"]))
    width = step * summary["query_interval"]
    count = (n + width - 1) // width
    if row["num_queries"] != count:
        raise ValueError(f"expected {count} queries from sampling and frame count")
    fast = _probabilities(row["paligemma_scores"], count, "paligemma_scores")
    fused = _probabilities(row["query_scores"], count, "query_scores")
    triggered = fast >= summary["anomaly_threshold"]
    if triggered.sum() != row["trigger_count"]:
        raise ValueError("trigger_count disagrees with Fast scores")
    if not np.array_equal(fused[~triggered], fast[~triggered]):
        raise ValueError("non-triggered queries must use Fast unchanged")

    # Only the first ten trigger_details are persisted, rounded to four places.
    # Invert the original full-precision fusion instead, never the smoothed scores.
    alpha = summary["fusion_alpha"]
    slow = np.full(count, np.nan)
    recovered = (fused[triggered] - alpha * fast[triggered]) / (1 - alpha)
    if not np.all((recovered >= -1e-9) & (recovered <= 1 + 1e-9)):
        raise ValueError("reconstructed Slow probability outside [0, 1]")
    # The binary evaluator returns float32 softmax probabilities as Python
    # floats. Undo inversion noise (e.g. 0.5 becoming 0.4999999999999999)
    # only when the float32 candidate reproduces the logged fusion exactly.
    candidate = recovered.astype(np.float32).astype(np.float64)
    exact = alpha * fast[triggered] + (1 - alpha) * candidate == fused[triggered]
    recovered[exact] = candidate[exact]
    slow[triggered] = recovered.clip(0, 1)
    for detail, i in zip(row.get("trigger_details", []), np.flatnonzero(triggered)):
        if detail["query_idx"] != i or not math.isclose(
                slow[i], detail["streamforest_score"], abs_tol=5.01e-5):
            raise ValueError(f"trigger_details inconsistent at query {i}")

    events = row["events_frames"]
    if any(not isinstance(a, int) or not isinstance(b, int) or a > b or b < 0
           for a, b in events):
        raise ValueError("invalid events_frames")
    labels = make_gt_labels_from_anno({"intervals_raw": events}, n, fps).astype(bool)
    starts = np.arange(0, n, width)
    ends = np.minimum(starts + width, n)
    # The last sampled frame precedes the end of its score's coverage window.
    query_frames = ((ends - 1) // step) * step
    gt = labels[query_frames]
    pos = np.add.reduceat(labels, starts, dtype=np.int64)
    intervals = tuple((max(0, a), min(n - 1, b)) for a, b in events if a < n)
    return Video(key, fast, fused, triggered, slow, gt, pos, ends - starts - pos,
                 row.get("video_name", key), fps, query_frames, intervals)


def load_attempt(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8-sig"))
    data = json.loads((directory / "video_results.json").read_text(encoding="utf-8-sig"))
    if summary.get("smoke_test") or summary.get("num_failed_videos") or summary.get("failed_videos"):
        raise ValueError("smoke tests and failed evaluations cannot be used for Stage 1")
    if (summary["score_fusion"] != "weighted" or summary["trigger_mode"] != "score"
            or summary["input_mode"] != "single_frame" or summary["sf_scoring_method"] != "binary"):
        raise ValueError("expected single_frame, score trigger, binary Slow and weighted fusion")
    if summary.get("memory_ablation", {}).get("variant", "full") != "full":
        raise ValueError("use the Full reference run, not a memory ablation")
    if not 0 <= summary["fusion_alpha"] < 1:
        raise ValueError("fusion_alpha must be in [0, 1) to recover Slow")
    for field in ("anomaly_threshold", "online_smooth_alpha", "online_smooth_beta"):
        if not 0 <= summary[field] <= 1:
            raise ValueError(f"invalid {field}")
    if summary["target_fps"] != 4 or summary["query_interval"] != 4:
        raise ValueError("expected single-frame sampling at 4 FPS and 4 samples/query")
    if not isinstance(data, dict) or not data:
        raise ValueError("empty or invalid video_results.json")
    videos = []
    for key, row in data.items():
        try:
            videos.append(_video(key, row, summary))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
    counts = {
        "num_videos": len(videos), "num_selected_videos": len(videos),
        "total_frames": sum(row["n_frames"] for row in data.values()),
        "total_queries": sum(len(v.fast) for v in videos),
        "total_triggers": sum(int(v.triggered.sum()) for v in videos),
    }
    for field, actual in counts.items():
        if summary[field] != actual:
            raise ValueError(f"{field}: summary says {summary[field]}, reconstructed {actual}")
    return summary, videos
