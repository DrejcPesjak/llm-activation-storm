from __future__ import annotations

import unittest

import torch

from activation_storm.models.base import simple_logit_lens


class SimpleLogitLensTests(unittest.TestCase):
    def test_steps_run_in_order(self):
        """prepare, then the norm, then the unembedding, then the soft cap."""
        calls: list[str] = []

        def prepare(residual):
            calls.append("prepare")
            return residual

        def apply_norm(residual):
            calls.append("norm")
            return residual

        def unembed(residual):
            calls.append("unembed")
            return residual

        simple_logit_lens(
            torch.zeros(4),
            prepare=prepare,
            apply_norm=apply_norm,
            unembed=unembed,
        )
        self.assertEqual(calls, ["prepare", "norm", "unembed"])

    def test_shape_in_and_out(self):
        logits = simple_logit_lens(torch.ones(4), unembed=lambda residual: residual)
        self.assertEqual(tuple(logits.shape), (4,))

    def test_norm_is_skipped_when_the_model_has_none(self):
        """TransformerLens passes apply_norm=None for models without a final norm."""
        logits = simple_logit_lens(
            torch.tensor([1.0, 2.0, 3.0, 4.0]),
            apply_norm=None,
            unembed=lambda residual: residual,
        )
        self.assertTrue(torch.equal(logits, torch.tensor([1.0, 2.0, 3.0, 4.0])))

    def test_soft_cap_is_applied_last(self):
        big = torch.tensor([100.0, -100.0, 0.0, 50.0])
        logits = simple_logit_lens(big, unembed=lambda residual: residual, soft_cap=10.0)
        self.assertLessEqual(float(logits.abs().max()), 10.0)

        uncapped = simple_logit_lens(big, unembed=lambda residual: residual)
        self.assertGreater(float(uncapped.abs().max()), 10.0)

    def test_preparing_before_the_norm_is_not_the_same_as_after(self):
        """Why prepare and apply_norm are separate arguments.

        Gemma moves the values onto the unembedding matrix's dtype *before* the
        norm runs. Doing it afterwards gives different numbers, so the order is
        load-bearing and not a matter of taste.
        """
        # Values chosen so half precision actually loses something: the spacing
        # between representable float16 values near 4096 is 4.
        hidden = torch.tensor([4096.0, 4097.0, 4098.0, 4099.0])
        to_half = lambda residual: residual.to(dtype=torch.float16)
        normalise = lambda residual: residual / residual.norm()

        before = simple_logit_lens(
            hidden, prepare=to_half, apply_norm=normalise, unembed=lambda r: r
        )
        after = simple_logit_lens(
            hidden, apply_norm=lambda r: to_half(normalise(r)), unembed=lambda r: r
        )
        self.assertFalse(torch.equal(before.float(), after.float()))


if __name__ == "__main__":
    unittest.main()
