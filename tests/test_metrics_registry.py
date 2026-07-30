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
from activation_storm.types import TopToken, ModelInfo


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
            layer: [TopToken(token_id=0, token="a", logit=1.0)] for layer in range(layers)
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
        """In declaration order, which is also the order they go out as JSON."""
        self.assertEqual(
            metric_names("activation"),
            ["layer_variance", "kurtosis", "top_energy_share", "participation_ratio"],
        )
        self.assertEqual(
            metric_names("attention"), ["mean_entropy", "sink_mass", "sink_head_ratio"]
        )
        self.assertEqual(metric_names("contribution"), ["logit_shift_rms"])

    def test_every_metric_declares_a_known_group_and_need(self):
        for info in list_metrics():
            with self.subTest(metric=info.name):
                self.assertIn(info.group, GROUPS)
                self.assertIn(info.needs, NEEDS)
                self.assertIn(info.unit, ("", "percent"))
                self.assertGreaterEqual(info.decimals, 0)
                self.assertTrue(info.description)

    def test_what_is_needed_is_known_before_running(self):
        self.assertTrue(needs_attention())
        self.assertTrue(needs_logits())


class ComputeMetricsTests(unittest.TestCase):
    def test_every_layer_gets_every_metric(self):
        run = compute_metrics(fake_activations(layers=3))
        self.assertEqual([entry.layer for entry in run.layers], [0, 1, 2])
        for entry in run.layers:
            self.assertEqual(set(entry.metrics), set(metric_names()))

    def test_the_result_carries_the_prompt_so_it_stands_on_its_own(self):
        """Everything needed to save the run, with no tensors left in it."""
        activations = fake_activations()
        run = compute_metrics(activations)
        activations.release()

        self.assertEqual(run.prompt, "hi")
        self.assertEqual(run.rendered_prompt, "hi")
        self.assertEqual(run.tokens, ["h", "i", "!"])
        self.assertEqual(run.prompt_token_mask, [True, True, True])
        self.assertEqual(run.target_position, 2)
        self.assertEqual(run.target_token, "!")
        self.assertEqual(run.model.id, "tl:fake")

    def test_the_metric_order_is_the_order_they_were_declared(self):
        """This order becomes the key order of the JSON the browser reads."""
        run = compute_metrics(fake_activations())
        self.assertEqual(list(run.layers[0].metrics), metric_names())

    def test_missing_attention_gives_not_a_number_rather_than_raising(self):
        run = compute_metrics(fake_activations(with_attention=False))
        entry = run.layers[0]
        self.assertTrue(math.isnan(entry.metrics["mean_entropy"]))
        self.assertTrue(math.isnan(entry.metrics["sink_mass"]))
        # the residual metrics still work
        self.assertFalse(math.isnan(entry.metrics["kurtosis"]))

    def test_missing_logits_gives_not_a_number_rather_than_raising(self):
        """Some models cap their final logits so the lens is meaningless."""
        run = compute_metrics(fake_activations(with_logits=False))
        entry = run.layers[0]
        self.assertTrue(math.isnan(entry.metrics["logit_shift_rms"]))
        self.assertFalse(math.isnan(entry.metrics["layer_variance"]))

    def test_values_are_rounded_to_six_places(self):
        entry = compute_metrics(fake_activations()).layers[0]
        value = entry.metrics["layer_variance"]
        self.assertEqual(value, round(value, 6))

class RegistrationLimitTests(unittest.TestCase):
    def tearDown(self):
        from activation_storm.metrics.registry import _REGISTRY

        _REGISTRY.pop("my_sparsity", None)

    def test_a_brand_new_metric_name_is_accepted(self):
        """The whole point of the flat mapping: a metric can have any name."""
        from activation_storm.metrics.registry import metric as register_metric

        @register_metric(
            name="my_sparsity", group="activation", label="My Sparsity", needs="residual"
        )
        def my_sparsity(residual):
            return float((residual.abs() < 0.5).float().mean())

        self.assertIn("my_sparsity", metric_names())
        for entry in compute_metrics(fake_activations()).layers:
            self.assertIn("my_sparsity", entry.metrics)
            self.assertFalse(math.isnan(entry.metrics["my_sparsity"]))

    def test_a_metric_name_with_spaces_is_refused(self):
        """The name becomes a JSON key and a column heading."""
        from activation_storm.metrics.registry import metric as register_metric

        for bad_name in ("my sparsity", "MySparsity", "9lives", ""):
            with self.subTest(name=bad_name), self.assertRaises(ValueError):
                @register_metric(
                    name=bad_name, group="activation", label="Nope", needs="residual"
                )
                def _unused(residual):
                    return 0.0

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

    def test_an_unknown_unit_or_invalid_precision_is_refused(self):
        from activation_storm.metrics.registry import metric as register_metric

        with self.assertRaises(ValueError):
            register_metric(
                name="my_sparsity",
                group="activation",
                label="My Sparsity",
                needs="residual",
                unit="pixels",
            )
        with self.assertRaises(ValueError):
            register_metric(
                name="my_sparsity",
                group="activation",
                label="My Sparsity",
                needs="residual",
                decimals=-1,
            )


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
