"""End-to-end CPU checks against the evaluator's explicit frame expansion."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eval_utils.vad.detect_utils import compute_metrics, make_gt_labels_from_anno, online_smooth_scores
from verification.analysis.__main__ import main
from verification.analysis.records import load_attempt


def fixture(no_triggers=False):
    # Non-integer FPS, partial last groups, both GT classes within a single
    # query, overlapping intervals, ties, and triggers on both sides of a cut.
    examples = [
        ("a", 29.97, 89, [[24, 51], [49, 57]], [.5, .7, .1, .9], [.1, .9, None, .8]),
        ("b", 8, 17, [], [.8, .7, .8], [.95, .2, .1]),
        ("c", 4, 48, [[12, 29]], [.6] * 12, [.8] * 12),
    ]
    summary = dict(dataset="ucf-crime", input_mode="single_frame", target_fps=4, query_interval=4,
                   trigger_mode="score", score_fusion="weighted", sf_scoring_method="binary",
                   fusion_alpha=.4, anomaly_threshold=.5, online_smooth_alpha=.6, online_smooth_beta=.95,
                   num_selected_videos=len(examples), num_videos=len(examples), num_failed_videos=0,
                   total_queries=0, total_triggers=0, total_frames=0, memory_ablation={"variant": "full"})
    labels, fast_frames, raw, online = [], [], [], []
    data = {}
    for key, fps, n, events, fast, slow in examples:
        if no_triggers:
            fast, slow = [.1] * len(fast), [None] * len(fast)
        fused = [p if s is None else .4 * p + .6 * s for p, s in zip(fast, slow)]
        details = [dict(query_idx=i, streamforest_score=round(s, 4))
                   for i, s in enumerate(slow) if s is not None]
        data[key] = dict(fps=fps, n_frames=n, events_frames=events, paligemma_scores=fast,
                         num_queries=len(fast), trigger_count=len(details), query_scores=fused,
                         trigger_details=details[:10])
        summary["total_queries"] += len(fast)
        summary["total_triggers"] += len(details)
        summary["total_frames"] += n
        labels.extend(make_gt_labels_from_anno({"intervals_raw": events}, n, fps))
        for target, scores in ((raw, fused), (online, online_smooth_scores(fused, .6, .95)),
                               (fast_frames, fast)):
            target.extend(np.repeat(np.repeat(scores, 4), int(fps / 4))[:n])
    for field, scores in (("metrics_raw", raw), ("metrics_online_smoothed", online),
                          ("metrics_pg_only", fast_frames)):
        summary[field] = compute_metrics(scores, labels)
    return summary, data


def save_fixture(path, summary, data):
    for name, payload in (("summary", summary), ("video_results", data)):
        (path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.output = self.source / "report"
        self.args = ["--input", str(self.source), "--output", str(self.output)]
        self.summary, self.data = fixture()
        save_fixture(self.source, self.summary, self.data)

    def test_inversion_and_frame_alignment(self):
        _, (a, b, c) = load_attempt(self.source)
        np.testing.assert_array_equal(a.positives, [4, 28, 2, 0])
        np.testing.assert_array_equal(a.negatives, [24, 0, 26, 5])
        np.testing.assert_array_equal(a.gt, [False, True, False, False])
        np.testing.assert_array_equal(b.negatives, [8, 8, 1])
        np.testing.assert_allclose(a.slow, [.1, .9, np.nan, .8])
        np.testing.assert_allclose(c.slow, [.8] * 12)

    def test_inversion_preserves_binary_boundary(self):
        row = self.data["c"]
        row["paligemma_scores"][-1] = 1.0
        row["query_scores"][-1] = .4 + .6 * .5
        save_fixture(self.source, self.summary, self.data)
        _, videos = load_attempt(self.source)
        self.assertEqual(videos[-1].slow[-1], .5)

    def test_full_sweep(self):
        with redirect_stdout(io.StringIO()):
            main(self.args)
        for stem in ("run_lengths", "slow_stability", "tradeoff"):
            self.assertTrue((self.output / f"{stem}.png").read_bytes().startswith(b"\x89PNG"))
        for stem in ("cases", "runs", "stability", "replay"):
            self.assertTrue((self.output / f"{stem}.csv").is_file())
        self.assertIn("periodic_2", (self.output / "report.md").read_text(encoding="utf-8"))
        stats = json.loads((self.output / "analysis.json").read_text())
        rows = {r["policy"]: r for r in stats["replay"]}
        self.assertEqual(rows["full"]["calls"], 18)
        self.assertEqual(rows["fast"]["calls"], 0)
        self.assertEqual(rows["first"]["calls"], 4)
        self.assertEqual(rows["first"]["reused"], 14)
        self.assertEqual(rows["first"]["reuse_new_fn"], 1)
        self.assertEqual(rows["first"]["reuse_new_fp"], 2)
        self.assertEqual(rows["periodic_2"]["calls"], 10)
        for group, prefix in (("metrics_raw", "raw"), ("metrics_online_smoothed", "online")):
            for key, col in (("roc_auc", "auc"), ("ap", "ap")):
                self.assertAlmostEqual(rows["full"][f"{prefix}_{col}"], self.summary[group][key])
        for r in rows.values():
            self.assertEqual(r["calls"] + r["reused"] + r["skipped_to_fast"], 18)

    def test_no_triggers(self):
        save_fixture(self.source, *fixture(no_triggers=True))
        with redirect_stdout(io.StringIO()):
            main(self.args + ["--no-plots"])
        report = json.loads((self.output / "analysis.json").read_text())
        self.assertEqual(report["runs"]["count"], 0)
        self.assertTrue(all(row["call_reduction"] is None for row in report["replay"]))

    def test_reject_invalid_inputs(self):
        for field, value in (("smoke_test", True), ("num_failed_videos", 1),
                             ("score_fusion", "adaptive"), ("fusion_alpha", 1),
                             ("total_triggers", 0), ("total_frames", 100),
                             ("memory_ablation", {"variant": "wo_pool"})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                save_fixture(self.source, {**self.summary, field: value}, self.data)
                load_attempt(self.source)
        for field, value in (("trigger_count", 0), ("num_queries", 3),
                             ("query_scores", [1, .6, .1, .9]),
                             ("query_scores", [.3, .6, .2, .9]),
                             ("paligemma_scores", [np.nan, .7, .1, .9])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = {**self.data, "a": {**self.data["a"], field: value}}
                save_fixture(self.source, self.summary, data)
                load_attempt(self.source)

    def test_fail_before_writing_on_mismatched_metrics_or_lower_threshold(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(self.args + ["--thresholds", "0.4"])
        self.summary["metrics_online_smoothed"]["ap"] += .001
        save_fixture(self.source, self.summary, self.data)
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            main(self.args)
        self.assertIn("metrics_online_smoothed.ap mismatch", errors.getvalue())
        self.assertFalse(self.output.exists())
