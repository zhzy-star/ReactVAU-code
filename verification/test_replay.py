"""Regression tests for query-level policy decisions and score provenance."""

from types import SimpleNamespace
import unittest

import numpy as np

from verification.analysis.replay import Policy, replay


def fixture(fast, key="video"):
    fast = np.asarray(fast, dtype=float)
    triggered = fast >= 0.5
    slow = np.where(triggered, np.linspace(0, 1, len(fast)), np.nan)
    fused = np.where(triggered, 0.4 * fast + 0.6 * slow, fast)
    return SimpleNamespace(key=key, fast=fast, slow=slow, triggered=triggered, fused=fused)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.video = fixture([0.5, 0.6, 0.8, 0.1, 0.9, 0.5, 0.2])

    def test_periodic_resets_at_gaps_and_uses_current_fast(self):
        v = self.video
        scores, called, reused, ref = replay(v, Policy("periodic", 2), 0.4)
        np.testing.assert_array_equal(ref, [0, 0, 2, -1, 4, 4, -1])
        np.testing.assert_array_equal(np.flatnonzero(called), [0, 2, 4])
        np.testing.assert_array_equal(np.flatnonzero(reused), [1, 5])
        np.testing.assert_array_equal(scores[called], v.fused[called])
        np.testing.assert_allclose(scores[reused], 0.4 * v.fast[[1, 5]] + 0.6 * v.slow[[0, 4]])

    def test_extremes(self):
        v = self.video
        for policy in (Policy("full"), Policy("periodic", 1), Policy("random", 1),
                       Policy("delta", 0), Policy("threshold", 0.5)):
            scores, called, reused, _ = replay(v, policy, 0.4)
            np.testing.assert_array_equal(scores, v.fused)
            np.testing.assert_array_equal(called, v.triggered)
            self.assertFalse(reused.any())
        for policy in (Policy("first"), Policy("periodic", 50), Policy("random", 0)):
            np.testing.assert_array_equal(replay(v, policy, 0.4)[3], [0, 0, 0, -1, 4, 4, -1])
        for policy in (Policy("fast"), Policy("threshold", 1)):
            scores, called, reused, ref = replay(v, policy, 0.4)
            np.testing.assert_array_equal(scores, v.fast)
            self.assertFalse((called | reused).any())
            self.assertTrue((ref == -1).all())

    def test_delta_from_last_real_call_and_threshold_without_reuse(self):
        v = fixture([0.5, 0.625, 0.75, 0.625, 0.5])
        np.testing.assert_array_equal(replay(v, Policy("delta", 0.25), 0.4)[3], [0, 0, 2, 2, 4])
        np.testing.assert_array_equal(replay(v, Policy("threshold", 0.75), 0.4)[3], [-1, -1, 2, -1, -1])

    def test_random_is_reproducible_per_video_and_prefix(self):
        v = fixture([0.9] * 80)
        policy = Policy("random", 0.5)
        ref = replay(v, policy, 0.4)[3]
        other = replay(fixture(v.fast, key="other"), policy, 0.4)[3]
        self.assertFalse(np.array_equal(ref, other))
        self.assertFalse(np.array_equal(ref, replay(v, policy, 0.4, seed=0)[3]))
        np.testing.assert_array_equal(ref[:50], replay(fixture(v.fast[:50]), policy, 0.4)[3])

    def test_no_read_of_skipped_or_future_slow_scores(self):
        for policy in (Policy("periodic", 2), Policy("delta", 0.25), Policy("first"),
                       Policy("random", 0.5), Policy("threshold", 0.8)):
            v = fixture(self.video.fast)
            scores, called, _, ref = replay(v, policy, 0.4)
            v.fused[~called] = np.nan
            v.slow[~called] = np.nan
            np.testing.assert_array_equal(scores, replay(v, policy, 0.4)[0])
            self.assertTrue((ref <= np.arange(len(ref))).all())
            self.assertTrue(called[ref[ref >= 0]].all())

    def test_no_candidates(self):
        v = fixture([0.1, 0.2])
        scores, called, reused, _ = replay(v, Policy("first"), 0.4)
        np.testing.assert_array_equal(scores, v.fast)
        self.assertFalse((called | reused).any())

    def test_invalid_config(self):
        for args in [("periodic", 0), ("periodic", 1.5), ("threshold", -0.1),
                     ("delta", np.nan), ("random", 1.1), ("other",), ("first", 1)]:
            with self.assertRaises(ValueError):
                Policy(*args)
        for alpha in (np.nan, -0.1, 1):
            with self.assertRaises(ValueError):
                replay(self.video, Policy("first"), alpha)


if __name__ == "__main__":
    unittest.main()
