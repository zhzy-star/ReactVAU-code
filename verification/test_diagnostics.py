"""Boundary and denominator checks for the phase-one Slow diagnostics."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from verification.analysis.diagnostics import CASE_FIELDS, PAIR_FIELDS, RUN_FIELDS, analyze


def video(name, scores, labels=None):
    slow = np.asarray(scores, dtype=float)
    return SimpleNamespace(
        key=name, fast=np.where(np.isnan(slow), 0.1, 0.8),
        slow=slow, triggered=np.isfinite(slow),
        gt=np.zeros(len(slow), dtype=bool) if labels is None else np.asarray(labels, dtype=bool),
    )


class DiagnosticsTests(unittest.TestCase):
    def test_runs_do_not_cross_gaps_or_video_boundaries(self):
        videos = [
            video("a", [0.1, 0.1, np.nan, 0.1]),
            video("b", [0.1] * 3 + [np.nan] + [0.1] * 5 + [np.nan] + [0.1] * 10),
        ]
        stats, runs, pairs, cases = analyze(videos)
        json.dumps((stats, runs, pairs, cases), allow_nan=False)
        for rows, fields in [(runs, RUN_FIELDS), (pairs, PAIR_FIELDS), (cases, CASE_FIELDS)]:
            self.assertEqual(tuple(rows[0]), fields)
        self.assertEqual([(r["start"], r["end"]) for r in runs],
                         [(0, 1), (3, 3), (0, 2), (4, 8), (10, 19)])
        self.assertEqual([r["length"] for r in runs], [2, 1, 3, 5, 10])
        self.assertEqual([r["streak"] for r in cases[:6]], [1, 2, 1, 1, 2, 3])
        self.assertEqual(len(pairs), 16)
        summary = stats["runs"]
        self.assertEqual(summary["repeat_fraction"], 16 / 21)
        self.assertEqual(summary["coverage_ge"], {"3": 18 / 21, "5": 15 / 21, "10": 10 / 21})
        self.assertEqual(summary["median"], 3)
        self.assertAlmostEqual(summary["p90"], 8)
        self.assertAlmostEqual(summary["p95"], 9)

    def test_same_class_streaks_and_reference_changes(self):
        scores = [0.1, 0.1, 0.8, 0.5, 0.49, 0.49, 0.25]
        labels = [0, 0, 0, 1, 1, 1, 0]
        stats, _, pairs, cases = analyze([video("v", scores, labels)])
        self.assertEqual([r["case"] for r in cases], list("BBCADDB"))
        self.assertEqual([r["streak"] for r in cases], [1, 2, 1, 1, 1, 2, 1])
        self.assertEqual(stats["cases"]["B"]["repeat_fraction"], 1 / 3)
        self.assertEqual(stats["cases"]["D"]["repeat_fraction"], 1 / 2)
        self.assertEqual(stats["cases"]["D"]["fraction"], 2 / 7)
        self.assertAlmostEqual(pairs[3]["delta_prev"], 0.01)
        self.assertAlmostEqual(pairs[3]["delta_first"], 0.39)
        self.assertTrue(pairs[3]["flip_prev"])
        self.assertFalse(pairs[3]["flip_first"])
        self.assertEqual(stats["stability"]["prev"]["fraction_lt"]["0.05"], 3 / 6)
        self.assertEqual(stats["stability"]["first"]["fraction_lt"]["0.05"], 1 / 6)

    def test_threshold_semantics(self):
        v = video("v", [0, 0.1, 0.1])
        stats, _, _, _ = analyze([v], slow_threshold=0.1)
        self.assertEqual(stats["stability"]["prev"]["fraction_lt"]["0.1"], 1 / 2)
        self.assertEqual(stats["stability"]["first"]["fraction_lt"]["0.1"], 0)
        self.assertEqual(stats["stability"]["prev"]["flips"], 1)
        self.assertEqual(stats["stability"]["first"]["flips"], 2)
        with self.assertRaises(ValueError):
            analyze([v], slow_threshold=float("nan"))

    def test_no_comparisons(self):
        for videos in ([], [video("v", [np.nan])]):
            stats, runs, pairs, cases = analyze(videos)
            self.assertEqual((runs, pairs, cases), ([], [], []))
            self.assertIsNone(stats["runs"]["repeat_fraction"])
            self.assertIsNone(stats["cases"]["D"]["fraction"])
            json.dumps(stats, allow_nan=False)
        stats, _, _, _ = analyze([video("one", [0.9])])
        self.assertEqual(stats["runs"]["repeat_fraction"], 0)
        self.assertIsNone(stats["stability"]["prev"]["flip_fraction"])
        self.assertIsNone(stats["cases"]["D"]["repeat_fraction"])


if __name__ == "__main__":
    unittest.main()
