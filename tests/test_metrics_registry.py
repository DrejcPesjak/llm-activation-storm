from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from activation_storm.activations import Activations
from activation_storm.metrics import (
    compute_metrics,
    list_metrics,
    metric_names,
    needs_attention,
    needs_logits,
)
from activation_storm.metrics.registry import GROUPS, NEEDS
from activation_storm.types import LogitToken, ModelInfo


def fake_activations(*, with_attention=True, with_logits=True, layers=2, width=4, tokens=3):
    torch.manual_seed(0)
    vocab = 6
    stages = {-1: {"embeddings": torch.rand(tokens, width)}}
    for layer in range(layers):
        stages[layer] = {"resid_after_mlp": torch.rand(tokens, width)}

    attentions = None
    if with_attention:
        attentions = {}
        for layer in range(layers):
            raw = torch.rand(2, tokens, tokens)
            attentions[layer] = raw / raw.sum(-1, keepdim=True)

    layer_logits = None
    top_tokens = {}
    if with_logits:
        layer_logits = {layer: torch.rand(vocab) for layer in range(-1, layers)}
        top_tokens = {
            layer: [LogitToken(token_id=0, token="a", logit=1.0)] for layer in range(layers)
        }

    return Activations(
        model=ModelInfo(
            id="tl:fake",
            label="Fake",
            layer_count=layers,
            layer_width=width,
            stage_sequence=["embeddings", "resid_after_mlp"],
        ),
        prompt="hi",
        rendered_prompt="hi",
        tokens=["h", "i", "!"][:tokens],
        token_ids=list(range(tokens)),
        prompt_token_mask=[True] * tokens,
        positions=list(range(tokens)),
        target_position=tokens - 1,
        target_token="!",
        target_token_id=tokens - 1,
        stages=stages,
        attentions=attentions,
        layer_logits=layer_logits,
        layer_top_tokens=top_tokens,
    )


class RegistryShapeTests(unittest.TestCase):
    def test_the_eight_built_in_metrics_are_registered(self):
        self.assertEqual(
            metric_names("activation"),
            ["kurtosis", "layer_variance", "participation_ratio", "top_energy_share"],
        )
        self.assertEqual(
            metric_names("attention"), ["mean_entropy", "sink_head_ratio", "sink_mass"]
        )
        self.assertEqual(metric_names("contribution"), ["logit_shift_rms"])

    def test_every_metric_declares_a_known_group_and_need(self):
        for info in list_metrics():
            with self.subTest(metric=info.name):
                self.assertIn(info.group, GROUPS)
                self.assertIn(info.needs, NEEDS)

    def test_what_is_needed_is_known_before_running(self):
        self.assertTrue(needs_attention())
        self.assertTrue(needs_logits())


class ComputeMetricsTests(unittest.TestCase):
    def test_every_layer_gets_every_metric(self):
        layer_analysis = compute_metrics(fake_activations(layers=3))
        self.assertEqual([entry.layer_index for entry in layer_analysis], [0, 1, 2])
        for entry in layer_analysis:
            self.assertIsNotNone(entry.activation_metrics.kurtosis)
            self.assertIsNotNone(entry.attention_metrics.sink_mass)
            self.assertIsNotNone(entry.contribution_metrics.logit_shift_rms)

    def test_missing_attention_gives_not_a_number_rather_than_raising(self):
        layer_analysis = compute_metrics(fake_activations(with_attention=False))
        entry = layer_analysis[0]
        self.assertTrue(math.isnan(entry.attention_metrics.mean_entropy))
        self.assertTrue(math.isnan(entry.attention_metrics.sink_mass))
        # the residual metrics still work
        self.assertFalse(math.isnan(entry.activation_metrics.kurtosis))

    def test_missing_logits_gives_not_a_number_rather_than_raising(self):
        """Some models cap their final logits so the lens is meaningless."""
        layer_analysis = compute_metrics(fake_activations(with_logits=False))
        entry = layer_analysis[0]
        self.assertTrue(math.isnan(entry.contribution_metrics.logit_shift_rms))
        self.assertFalse(math.isnan(entry.activation_metrics.layer_variance))

    def test_values_are_rounded_to_six_places(self):
        entry = compute_metrics(fake_activations())[0]
        value = entry.activation_metrics.layer_variance
        self.assertEqual(value, round(value, 6))


class RegistrationLimitTests(unittest.TestCase):
    def test_a_brand_new_metric_name_is_refused_with_a_reason(self):
        """New names are not possible until the log format stores a flat mapping.

        The browser and the log file both expect the fixed fields in types.py, so
        the registry says so plainly instead of failing inside a request.
        """
        from activation_storm.metrics.registry import metric as register_metric

        with self.assertRaises(ValueError) as caught:
            @register_metric(
                name="not_a_real_field",
                group="activation",
                label="Nope",
                needs="residual",
            )
            def _unused(residual):
                return 0.0

        message = str(caught.exception)
        self.assertIn("not_a_real_field", message)
        self.assertIn("kurtosis", message)

    def test_an_unknown_need_is_refused(self):
        from activation_storm.metrics.registry import metric as register_metric

        with self.assertRaises(ValueError):
            @register_metric(
                name="kurtosis", group="activation", label="K", needs="something_else"
            )
            def _unused(residual):
                return 0.0

    def test_an_unknown_group_is_refused(self):
        from activation_storm.metrics.registry import metric as register_metric

        with self.assertRaises(ValueError):
            @register_metric(name="kurtosis", group="nowhere", label="K", needs="residual")
            def _unused(residual):
                return 0.0


class SharedAttentionPassTests(unittest.TestCase):
    def test_the_three_attention_metrics_share_one_pass(self):
        """Three metrics, but the tensor must only be walked once per layer.

        Repeating it would cost roughly 180 ms per prompt on a 28-layer model at
        200 tokens, for numbers that are already known.
        """
        import activation_storm.metrics.attention as attention_module

        real = attention_module.compute_attention_entropy_metrics
        with mock.patch.object(
            attention_module, "compute_attention_entropy_metrics", side_effect=real
        ) as spy:
            compute_metrics(fake_activations(layers=4))

        self.assertEqual(spy.call_count, 4, "expected one pass per layer, not one per metric")


if __name__ == "__main__":
    unittest.main()
