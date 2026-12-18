"""Causality, held-out budgets and end-to-end CPU replay with synthetic logs."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from verification.analysis.records import load_attempt
from verification.reverify.__main__ import check_disjoint, main, pilot_split
from verification.reverify.budget import lock_settings
from verification.reverify.cache import Features, write_cache
from verification.reverify.gates import Gate, HeadDistances, Reverify, sweep
from verification.test_analysis import fixture, save_fixture


class GateTests(unittest.TestCase):
    def setUp(self):
        fast = np.array([.6, .63, .72, .77, .8, .1, .6, .75])
        slow = np.array([.2, .9, .9, .2, .3, np.nan, .2, .9])
        self.v = SimpleNamespace(key="v", fast=fast, triggered=fast >= .5, slow=slow,
                                 fused=.4 * fast + .6 * slow)
        self.gate = Reverify(.5, 4, 2.5)

    def test_asymmetric_uses_last_actual_call_and_hybrid_resets(self):
        _, _, _, ref = self.gate(self.v, Gate("asymmetric", 2, 3), .4)
        np.testing.assert_array_equal(ref, [0, 0, 2, 2, 2, -1, 6, 6])
        _, _, _, ref = self.gate(self.v, Gate("hybrid", .62, .1), .4)
        np.testing.assert_array_equal(ref, [-1, 1, 1, 3, 3, -1, -1, 7])

    def test_rsv_floor_ratio_renewal_and_expiry(self):
        _, _, _, ref = self.gate(self.v, Gate("rsv_fast", .1), .4)
        # At 2 the drift is .12, but .12 - .03 < .1. At 3 both tests pass.
        np.testing.assert_array_equal(ref, [0, 0, 0, 3, 3, -1, 6, 7])
        strict = Reverify(.5, 4, 10)
        _, _, _, ref = strict(self.v, Gate("rsv_fast", .1), .4)
        np.testing.assert_array_equal(ref, [0, 0, 0, 0, 4, -1, 6, 7])

    def test_head_reference_is_real_and_causal_for_all_rules(self):
        x = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]])
        groups = dict(verification=[0], anomaly=[0], random_42=[0])
        distances = HeadDistances({"v": x[:, None].astype(np.float16)}, groups, 4)
        gate = Reverify(.5, 4, 2.5, distances)
        _, _, _, ref = gate(self.v, Gate("rsv_verification", .5), .4)
        np.testing.assert_array_equal(ref, [0, 0, 2, 2, 2, -1, 6, 6])
        for rule in sweep(.5, [42], [.5], True):
            scores, called, _, ref = gate(self.v, rule, .4)
            v = SimpleNamespace(**vars(self.v))
            v.slow = np.where(called, v.slow, np.nan)
            v.fused = np.where(called, v.fused, np.nan)
            again, _, _, source = gate(v, rule, .4)
            np.testing.assert_array_equal(source, ref, err_msg=rule.name)
            np.testing.assert_array_equal(again, scores, err_msg=rule.name)
            self.assertTrue(np.isfinite(again).all())

    def test_lock_on_mean_rate_with_no_seed_or_accuracy_selection(self):
        validation = [dict(kind="random", setting=str(t), slow_rate=r)
                      for t, r in ((1, .1), (1, .3), (2, .18), (2, .2))]
        locks = lock_settings(validation, [.05, .19, .2])
        self.assertEqual([row["setting"] for row in locks], [None, "2", "1"])


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "results"
        self.test, self.cache = self.attempt("test")
        self.args = ["--input", str(self.test), "--output", str(self.output)]

    def attempt(self, name, copies=1):
        path = self.root / name
        path.mkdir()
        summary, data = fixture()
        for field in ("num_videos", "num_selected_videos", "total_frames", "total_queries", "total_triggers"):
            summary[field] *= copies
        save_fixture(path, summary, {f"{name}{i}{k}": v for i in range(copies) for k, v in data.items()})
        _, videos = load_attempt(path)
        cache = path / "cache"
        layout = dict(layers=2, heads_per_layer=2, head_dim=3, model="synthetic")
        rng = np.random.default_rng(7)
        write_cache(cache, path, videos, layout,
                    lambda v: rng.normal(size=(int(v.triggered.sum()), 4, 3)).astype(np.float16))
        return path, cache

    def test_pilot_repeatability_and_video_overlap(self):
        videos = [SimpleNamespace(key=str(i), video_name=str(i)) for i in range(15)]
        splits = pilot_split(videos, 7)
        self.assertEqual(splits, pilot_split(videos[::-1], 7))
        self.assertEqual([len(v) for v in splits.values()], [3, 3, 9])
        check_disjoint(splits)
        splits["test"][0].video_name = splits["calibration"][1].video_name
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check_disjoint(splits)

    def test_stale_cache_rejected(self):
        _, videos = load_attempt(self.test)
        with (self.test / "summary.json").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            Features(self.cache, self.test, videos)

    def test_single_log_pilot_with_heads(self):
        path, cache = self.attempt("pilot", copies=10)
        main(["--input", str(path), "--features", str(cache), "--pilot-split", "--top-k", "2",
              "--output", str(self.output), "--no-plots", "--seeds", "42", "--budgets", "1"])
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["pilot"])
        self.assertEqual(len(manifest["splits"]["test"]), 18)
        self.assertEqual(len(manifest["splits"]["calibration"]), 6)
        self.assertIn("rsv_verification", {r["kind"] for r in read_csv(self.output / "policies.csv")})

    def test_cpu_sweep_without_validation(self):
        main(self.args + ["--no-plots", "--seeds", "42"])
        rows = read_csv(self.output / "policies.csv")
        self.assertEqual(rows[0]["calls"], "18")
        self.assertIn("rsv_fast", {r["kind"] for r in rows})
        self.assertFalse((self.output / "budgets.csv").exists())
        self.assertFalse((self.output / "heads.csv").exists())

    def test_independent_calibration_validation_and_held_out_test(self):
        val, val_cache = self.attempt("validation")
        cal, cal_cache = self.attempt("calibration")
        main(self.args + ["--validation", str(val), "--calibration", str(cal),
                          "--features", str(self.cache), "--calibration-features", str(cal_cache),
                          "--validation-features", str(val_cache), "--top-k", "2",
                          "--seeds", "1", "2", "--budgets", ".05", "1", "--thresholds", ".05", ".5"])
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["selected_heads"]["verification"]), 2)
        self.assertEqual(len(read_csv(self.output / "heads.csv")), 4)
        self.assertTrue((self.output / "heads.png").read_bytes().startswith(b"\x89PNG"))
        self.assertTrue((self.output / "lag.png").is_file())
        locks = read_csv(self.output / "budgets.csv")
        by_kind = {r["kind"]: r for r in locks if r["budget"] == "1.0"}
        self.assertEqual(by_kind["rsv_random"]["runs"], "2")
        self.assertEqual(by_kind["rsv_verification"]["runs"], "1")
        self.assertTrue(any(r["runs"] == "0" for r in locks))
        selected = {(r["kind"], r["setting"]) for r in locks if r["runs"] != "0"}
        for r in read_csv(self.output / "policies.csv"):
            if r["kind"] not in ("fast", "full", "first"):
                self.assertIn((r["kind"], r["setting"]), selected)
            self.assertEqual(sum(int(r[k]) for k in ("calls", "reused", "skipped_to_fast")), 18)
