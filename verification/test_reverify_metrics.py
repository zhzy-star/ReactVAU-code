"""Synthetic checks of within-run pairs and decision-time event metrics."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from verification.reverify.metrics import EventMetrics, lag_rows


def video(slow, events=()):
    scores = np.asarray(slow)
    frames = np.arange(len(scores)) * 4 + 3
    gt = np.array([any(a <= t <= b for a, b in events) for t in frames])
    return SimpleNamespace(slow=scores, triggered=np.isfinite(scores), query_frames=frames,
                           gt=gt, events=events, fps=4.)


class LagTests(unittest.TestCase):
    def test_pairs_never_cross_gaps_or_videos(self):
        a = video([.4, .5, .6, .1, np.nan, .7])
        b = video([.1, .2])
        one, two, three, empty = lag_rows([a, b], [1, 2, 3, 10], .5)
        self.assertEqual((one["pairs"], one["flips"], one["flip_rate"]), (4, 2, .5))
        self.assertEqual((two["pairs"], two["neg_to_pos"], two["pos_to_neg"]), (2, 1, 1))
        self.assertEqual((three["pairs"], three["flips"]), (1, 0))
        self.assertIsNone(three["pos_to_neg_rate"])
        self.assertIsNone(empty["flip_rate"])
        json.dumps([one, two, three, empty], allow_nan=False)

    def test_condition_on_starting_class(self):
        row, = lag_rows([video([.1, .1, .2, .6, .2])], [1], .5)
        self.assertEqual(row["neg_to_pos_rate"], 1 / 3)
        self.assertEqual(row["pos_to_neg_rate"], 1)
        with self.assertRaises(ValueError):
            lag_rows([], [0], .5)


class EventTests(unittest.TestCase):
    def test_decision_timestamp_short_missed_and_overlapping_events(self):
        v = video([.5] * 5, [(1, 2), (3, 6), (8, 14), (13, 15)])
        m = EventMetrics(.5, 1.)
        scores = [.5, .6, .2, .9, .1]
        m.update(v, scores, scores, v.triggered, [False] * 5)
        row = m.summary()
        self.assertEqual(row["events"], 3)
        self.assertEqual(row["events_without_query"], 1)
        self.assertEqual(row["short_recall"], .5)
        self.assertEqual(row["long_recall"], 1.)
        self.assertEqual(row["event_recall"], 2 / 3)
        # The query at frame 3 is too late for [1,2], immediate for [3,6].
        self.assertEqual(row["mean_delay_s"], (0 + 7 / 4) / 2)
        self.assertEqual(row["false_alarm_rate"], .5)
        json.dumps(row, allow_nan=False)

    def test_skip_to_fast_and_carryover_outside_the_skipped_query(self):
        v = video([.3, .8, np.nan, .5], [(0, 7)])
        m = EventMetrics(.5, 1.)
        m.update(v, [.2, .2, .8, .6], [.5, .8, .1, .2], [0, 1, 0, 0], [0] * 4)
        row = m.summary()
        self.assertEqual((row["new_fn"], row["new_fp"]), (2, 2))
        self.assertEqual((row["skip_new_fn"], row["skip_new_fp"]), (1, 1))
        self.assertEqual(row["max_wrong_reuse"], 0)
        self.assertEqual(row["event_recall"], 0)
        self.assertIsNone(row["mean_delay_s"])
        self.assertIsNone(row["short_recall"])

    def test_wrong_reuse_streak_and_empty_classes(self):
        m = EventMetrics(.5, 1.)
        self.assertIsNone(m.summary()["false_alarm_rate"])
        for _ in range(2):
            v = video([.8] * 4)
            m.update(v, [.8, .8, .8, .8], [.1] * 4, [0, 1, 0, 0], [1, 0, 1, 1])
        row = m.summary()
        self.assertEqual(row["max_wrong_reuse"], 2)
        self.assertEqual(row["false_alarms"], 8)
        self.assertIsNone(row["event_recall"])
        self.assertIsNone(row["median_delay_s"])
