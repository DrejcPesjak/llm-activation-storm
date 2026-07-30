from __future__ import annotations

import unittest

import torch

from activation_storm.analysis_metrics import (
    compute_activation_kurtosis,
    compute_attention_entropy_metrics,
    compute_logit_shift_rms,
    compute_participation_ratio,
    compute_tensor_variance,
    compute_target_rms,
    compute_top_energy_share,
)
from activation_storm.capture import (
    apply_logit_soft_cap,
    top_logit_tokens,
)
from activation_storm.types import TopToken


class CaptureTests(unittest.TestCase):
    def test_apply_logit_soft_cap_leaves_logits_unchanged_when_disabled(self):
        logits = torch.tensor([1.0, 2.0], dtype=torch.float32)
        capped = apply_logit_soft_cap(logits, None)
        self.assertTrue(torch.equal(capped, logits))

    def test_top_logit_tokens_returns_sorted_top_k(self):
        logits = torch.tensor([0.5, 3.2, 1.1, 2.4], dtype=torch.float32)
        top_tokens = top_logit_tokens(
            logits,
            decode_token=lambda token_id: f"tok-{token_id}",
            token_factory=TopToken,
            limit=3,
        )
        self.assertEqual([entry.token_id for entry in top_tokens], [1, 3, 2])
        self.assertEqual(top_tokens[0].token, "tok-1")
        self.assertEqual(top_tokens[1].logit, 2.4)

    def test_tensor_rms_and_logit_shift_rms(self):
        values = torch.tensor([3.0, 4.0], dtype=torch.float32)
        self.assertAlmostEqual(compute_target_rms(values), 3.535533, places=5)
        self.assertAlmostEqual(
            compute_logit_shift_rms(torch.tensor([3.0, 5.0]), torch.tensor([1.0, 1.0])),
            1.581139,
            places=5,
        )

    def test_activation_distribution_metrics(self):
        values = torch.tensor(
            [
                [1.0, 1.0, 1.0, 12.0],
                [1.0, 2.0, 1.0, 10.0],
            ],
            dtype=torch.float32,
        )
        self.assertGreater(compute_tensor_variance(values), 0.0)
        self.assertGreater(compute_activation_kurtosis(values), 1.0)
        self.assertGreater(compute_top_energy_share(values), 0.5)
        self.assertGreaterEqual(compute_participation_ratio(values), 1.0)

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
        mean_entropy, sink_mass, sink_head_ratio = compute_attention_entropy_metrics(attention_probs)
        self.assertGreater(mean_entropy, 0.0)
        self.assertAlmostEqual(sink_mass, 0.55, places=5)
        self.assertAlmostEqual(sink_head_ratio, 0.75, places=5)

if __name__ == '__main__':
    unittest.main()
