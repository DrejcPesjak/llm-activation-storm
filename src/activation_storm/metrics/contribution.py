"""Metrics comparing one layer against the one before it."""

from __future__ import annotations

import torch

from ..analysis_metrics import compute_logit_shift_rms
from .registry import metric


@metric(
    name="logit_shift_rms",
    group="contribution",
    label="Logit Shift RMS",
    needs="logits_pair",
)
def logit_shift_rms(current: torch.Tensor, previous: torch.Tensor) -> float:
    """How much this layer moved the prediction."""
    return compute_logit_shift_rms(current, previous)
