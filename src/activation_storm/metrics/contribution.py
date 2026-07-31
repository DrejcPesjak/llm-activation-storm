"""Metrics comparing one layer against the one before it."""

from __future__ import annotations

import torch

from .registry import metric


def target_rms(values: torch.Tensor) -> float:
    """Return the RMS size of one layer's target-token residual vector.

    This is a simple proxy for how large the current residual state is at the
    prediction position, inspired by depth/variance analyses:
    https://arxiv.org/abs/2502.05795
    """

    if values.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(values.float().pow(2))).item())


@metric(
    name="logit_shift_rms",
    group="contribution",
    label="Logit Shift RMS",
    needs="logits_pair",
    description="How much this layer moves the next-token prediction compared with the layer before it.",
)
def logit_shift_rms(current: torch.Tensor, previous: torch.Tensor) -> float:
    """Measure how much one layer changes the next-token logits.

    This is a simple layer-contribution proxy built from LogitLens-style logits,
    motivated by the depth-utilization discussion in:
    https://arxiv.org/abs/2502.05795
    """

    if current.shape != previous.shape:
        raise ValueError(
            f"Expected matching logits shapes, got {tuple(current.shape)} and {tuple(previous.shape)}"
        )
    delta = current.float() - previous.float()
    return target_rms(delta) * 0.5
