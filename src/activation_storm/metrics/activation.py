"""Metrics over one layer's residual values, shaped [tokens, width]."""

from __future__ import annotations

import math

import torch

from .registry import metric


@metric(
    name="layer_variance",
    group="activation",
    label="Layer Variance",
    needs="residual",
    description="How much the layer residual values vary overall, a simple depth-growth proxy.",
)
def layer_variance(residual: torch.Tensor) -> float:
    """Return the variance of one layer's activation field.

    This is a simple depth-wise variance proxy for whether residual states are
    becoming more extreme as layers stack up:
    https://arxiv.org/abs/2502.05795
    """

    if residual.numel() == 0:
        return 0.0
    return float(residual.float().var(correction=0).item())


@metric(
    name="kurtosis",
    group="activation",
    label="Kurtosis",
    needs="residual",
    description="How uneven the channel magnitudes are; higher values mean stronger outlier channels.",
)
def kurtosis(residual: torch.Tensor) -> float:
    """Measure whether a few channels dominate the activation magnitudes.

    This first averages over tokens, then measures kurtosis across channels so
    the score reflects channel-level outliers rather than isolated scalar spikes:
    https://arxiv.org/abs/2405.19279
    """

    matrix = residual.float()
    if matrix.ndim == 1:
        channel_magnitudes = matrix.abs()
    else:
        channel_magnitudes = matrix.abs().mean(dim=tuple(range(matrix.ndim - 1)))
    if channel_magnitudes.numel() < 2:
        return 0.0
    centered = channel_magnitudes - channel_magnitudes.mean()
    variance = centered.pow(2).mean()
    if float(variance.item()) <= 1e-12:
        return 0.0
    fourth = centered.pow(4).mean()
    return float((fourth / (variance.pow(2) + 1e-12)).item())


@metric(
    name="top_energy_share",
    group="activation",
    label="Top Energy Share",
    needs="residual",
    unit="percent",
    decimals=1,
    description="How much of the layer energy sits in the strongest 1% of channels.",
)
def top_energy_share(residual: torch.Tensor, fraction: float = 0.01) -> float:
    """Measure how much channel energy sits in the strongest channels.

    This first averages squared activations into per-channel energy, then asks
    how much of the total is held by the top fraction of channels:
    https://arxiv.org/abs/2404.03605
    """

    if not (0 < fraction <= 1):
        raise ValueError("fraction must be in (0, 1].")
    matrix = residual.float()
    if matrix.ndim == 1:
        channel_energy = matrix.pow(2)
    else:
        channel_energy = matrix.pow(2).mean(dim=tuple(range(matrix.ndim - 1)))
    if channel_energy.numel() == 0:
        return 0.0
    top_k = max(1, math.ceil(channel_energy.numel() * fraction))
    top_energy = torch.topk(channel_energy, k=top_k).values.sum()
    total_energy = channel_energy.sum()
    if float(total_energy.item()) <= 1e-12:
        return 0.0
    return float((top_energy / total_energy).item())


@metric(
    name="participation_ratio",
    group="activation",
    label="Participation Ratio",
    needs="residual",
    description="Roughly how many dimensions are carrying meaningful signal here.",
)
def participation_ratio(residual: torch.Tensor) -> float:
    """Return a simple effective-rank style score for the activation field.

    Larger values mean the representation uses more directions instead of
    collapsing into a very small subspace, inspired by over-squashing /
    representational-collapse analyses:
    https://arxiv.org/abs/2406.04267
    """

    matrix = residual.float()
    if matrix.ndim > 2:
        matrix = matrix.reshape(-1, matrix.shape[-1])
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(0)
    if matrix.numel() == 0:
        return 0.0
    if matrix.shape[0] > 1:
        matrix = matrix - matrix.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(matrix)
    power = singular_values.pow(2)
    denominator = power.pow(2).sum()
    if float(denominator.item()) <= 1e-12:
        return 0.0
    numerator = power.sum().pow(2)
    return float((numerator / denominator).item())
