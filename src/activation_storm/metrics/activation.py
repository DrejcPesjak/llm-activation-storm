"""Metrics over one layer's residual values, shaped [tokens, width]."""

from __future__ import annotations

import torch

from ..analysis_metrics import (
    compute_activation_kurtosis,
    compute_participation_ratio,
    compute_tensor_variance,
    compute_top_energy_share,
)
from .registry import metric


@metric(
    name="layer_variance",
    group="activation",
    label="Layer Variance",
    needs="residual",
    description="How much the layer residual values vary overall, a simple depth-growth proxy.",
)
def layer_variance(residual: torch.Tensor) -> float:
    return compute_tensor_variance(residual)


@metric(
    name="kurtosis",
    group="activation",
    label="Kurtosis",
    needs="residual",
    description="How uneven the channel magnitudes are; higher values mean stronger outlier channels.",
)
def kurtosis(residual: torch.Tensor) -> float:
    return compute_activation_kurtosis(residual)


@metric(
    name="top_energy_share",
    group="activation",
    label="Top Energy Share",
    needs="residual",
    unit="percent",
    decimals=1,
    description="How much of the layer energy sits in the strongest 1% of channels.",
)
def top_energy_share(residual: torch.Tensor) -> float:
    return compute_top_energy_share(residual)


@metric(
    name="participation_ratio",
    group="activation",
    label="Participation Ratio",
    needs="residual",
    description="Roughly how many dimensions are carrying meaningful signal here.",
)
def participation_ratio(residual: torch.Tensor) -> float:
    return compute_participation_ratio(residual)
