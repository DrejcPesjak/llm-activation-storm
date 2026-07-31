"""The maths behind each metric, checked on hand-made tensors.

These used to live in test_capture.py, back when the maths sat in a separate
`analysis_metrics.py`. Each function now lives in the file that declares it as a
metric, so the tests follow it.
"""

from __future__ import annotations

import math
import unittest

import torch

from activation_storm.metrics.activation import (
    kurtosis,
    layer_variance,
    participation_ratio,
    top_energy_share,
)
from activation_storm.metrics.attention import attention_entropy_metrics
from activation_storm.metrics.contribution import logit_shift_rms, target_rms


class ContributionMathTests(unittest.TestCase):
    def test_tensor_rms_and_logit_shift_rms(self):
        values = torch.tensor([3.0, 4.0], dtype=torch.float32)
        self.assertAlmostEqual(target_rms(values), 3.535533, places=5)
        self.assertAlmostEqual(
            logit_shift_rms(torch.tensor([3.0, 5.0]), torch.tensor([1.0, 1.0])),
            1.581139,
            places=5,
        )

    def test_mismatched_logit_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            logit_shift_rms(torch.tensor([1.0, 2.0]), torch.tensor([1.0]))


class ActivationMathTests(unittest.TestCase):
    def test_activation_distribution_metrics(self):
        values = torch.tensor(
            [
                [1.0, 1.0, 1.0, 12.0],
                [1.0, 2.0, 1.0, 10.0],
            ],
            dtype=torch.float32,
        )
        self.assertGreater(layer_variance(values), 0.0)
        self.assertGreater(kurtosis(values), 1.0)
        self.assertGreater(top_energy_share(values), 0.5)
        self.assertGreaterEqual(participation_ratio(values), 1.0)

    def test_an_empty_tensor_does_not_raise(self):
        """Nothing here should blow up on an empty stage.

        `top_energy_share` gives not-a-number rather than zero, because its
        guard checks the channel count and a [0, width] tensor still has four
        channels -- they are just all empty. Pinned as it is, not fixed: this
        is how every number in the existing logs was produced.
        """
        empty = torch.zeros(0, 4)
        self.assertEqual(layer_variance(empty), 0.0)
        self.assertEqual(participation_ratio(empty), 0.0)
        self.assertTrue(math.isnan(top_energy_share(empty)))

    def test_a_one_dimensional_tensor_still_works(self):
        """The shape guards matter -- a stage can arrive flattened."""
        values = torch.tensor([1.0, 1.0, 1.0, 9.0], dtype=torch.float32)
        self.assertGreater(layer_variance(values), 0.0)
        self.assertGreater(top_energy_share(values), 0.5)
        self.assertGreaterEqual(participation_ratio(values), 1.0)


class AttentionMathTests(unittest.TestCase):
    def test_attention_entropy_metrics_capture_sink_behavior(self):
        attention_probs = torch.tensor(
            [
                [
                    [0.8, 0.2],
                    [0.6, 0.4],
                ],
                [
                    [0.5, 0.5],
                    [0.3, 0.7],
                ],
            ],
            dtype=torch.float32,
        )
        mean_entropy, sink_mass, sink_head_ratio = attention_entropy_metrics(attention_probs)
        self.assertGreater(mean_entropy, 0.0)
        self.assertAlmostEqual(sink_mass, 0.55, places=5)
        self.assertAlmostEqual(sink_head_ratio, 0.75, places=5)

    def test_a_wrongly_shaped_attention_tensor_is_refused(self):
        with self.assertRaises(ValueError):
            attention_entropy_metrics(torch.rand(2, 2, 2, 2))


if __name__ == "__main__":
    unittest.main()
