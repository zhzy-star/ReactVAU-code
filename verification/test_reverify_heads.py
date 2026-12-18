"""Synthetic AV checks, independent of torch and model weights."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from verification.reverify.extract import Capture, extract_batches
from verification.reverify.gates import select_heads
from verification.reverify.heads import cosine_distance, rank_heads


class HeadTests(unittest.TestCase):
    def test_separate_flip_and_anomaly_signals_across_batches_and_gaps(self):
        decisions = np.tile([0, 0, 1, 1], 70)
        labels = np.tile([0, 1, 0, 1], 70)
        triggered = np.ones(len(labels), dtype=bool)
        triggered[127] = False
        v = SimpleNamespace(key="v", triggered=triggered, slow=decisions, gt=labels)
        av = np.stack([2 * decisions - 1, 1 + labels, np.ones(len(labels))], axis=1)
        features = {"v": av[triggered, :, None].astype(np.float16)}
        rows = rank_heads([v], features, [1, 2, 3])
        self.assertAlmostEqual(rows[0]["verification_score"], 1)
        self.assertEqual(rows[0]["usable_lags"], 2)
        self.assertEqual(rows[0]["stable_pairs"] + rows[0]["flip_pairs"], 277 + 273)
        groups = select_heads(rows, 1, [42])
        self.assertEqual(groups["verification"], [0])
        self.assertEqual(groups["anomaly"], [1])
        self.assertEqual(groups, select_heads(rows[::-1], 1, [42]))
        with self.assertRaises(ValueError):
            rank_heads([v], features, [2])
        with self.assertRaises(ValueError):
            select_heads(rows, 4, [42])

    def test_zero_norm_and_direction(self):
        a = np.array([[0, 0], [0, 0], [2, 0], [3, 0]], dtype=np.float16)
        b = np.array([[0, 0], [0, 2], [-1, 0], [2, 0]], dtype=np.float16)
        np.testing.assert_allclose(cosine_distance(a, b), [0, 1, 2, 0])

    def test_capture_last_position_and_remove_hook_on_error(self):
        projection = Mock()
        layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=projection))
        model = Mock()
        model.language_model.model.layers = [layer]
        model.config.text_config.num_attention_heads = 2
        model.config.text_config.head_dim = 3
        capture = Capture(model)
        tensor = Mock(ndim=3, shape=(2, 730, 6))
        tensor.__getitem__ = Mock()
        with self.assertRaises(ValueError), ExitStack() as stack:
            capture.install(stack)
            hook = projection.register_forward_pre_hook.call_args.args[0]
            hook(projection, [tensor])
            tensor.__getitem__.assert_called_once_with((slice(None), -1, slice(None)))
            hook(projection, [tensor])
        projection.register_forward_pre_hook.return_value.remove.assert_called_once()

    def test_trigger_order_partial_batch_and_bad_score(self):
        v = SimpleNamespace(key="v", fast=np.array([.8, .1, .7, .6]),
                            triggered=np.array([True, False, True, True]))
        capture = SimpleNamespace(layers=[1, 2], heads=3, dim=4,
                                  take=lambda n: np.full((n, 6, 4), n, dtype=np.float16))
        x = extract_batches(v, iter([.8, .7, .6]), 2, np.asarray, capture, .001)
        self.assertEqual(x.shape, (3, 6, 4))
        np.testing.assert_array_equal(x[:, 0, 0], [2, 2, 1])
        with self.assertRaisesRegex(ValueError, "Fast scores differ"):
            extract_batches(v, iter([.7, .8, .6]), 2, np.asarray, capture, .001)
