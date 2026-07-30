"""Metrics over one layer's attention probabilities, shaped [heads, tokens, tokens].

These three are separate metrics because they are shown separately and a user may
want only one of them. They all fall out of the same single pass over the
attention tensor, so that pass is shared rather than repeated three times -- at
200 tokens on a 28-layer model, repeating it would cost around 180 ms per prompt
for nothing.
"""

from __future__ import annotations

import weakref

import torch

from ..analysis_metrics import compute_attention_entropy_metrics
from .registry import metric


# Remembers the last tensor's numbers so the three metrics below share one pass.
# A weak reference, so holding this cannot keep a released tensor alive.
_last_tensor: weakref.ReferenceType | None = None
_last_stats: tuple[float, float, float] | None = None


def _stats(attention: torch.Tensor) -> tuple[float, float, float]:
    global _last_tensor, _last_stats
    if _last_tensor is not None and _last_stats is not None and _last_tensor() is attention:
        return _last_stats

    stats = compute_attention_entropy_metrics(attention)
    try:
        _last_tensor = weakref.ref(attention)
        _last_stats = stats
    except TypeError:  # not every tensor kind can be weakly referenced
        _last_tensor = None
        _last_stats = None
    return stats


@metric(
    name="mean_entropy",
    group="attention",
    label="Mean Entropy",
    needs="attention",
    description="How spread out attention is across source tokens, averaged over heads and query positions.",
)
def mean_entropy(attention: torch.Tensor) -> float:
    return _stats(attention)[0]


@metric(
    name="sink_mass",
    group="attention",
    label="Sink Mass",
    needs="attention",
    description="How much attention flows into the first token on average, a common sink location.",
)
def sink_mass(attention: torch.Tensor) -> float:
    return _stats(attention)[1]


@metric(
    name="sink_head_ratio",
    group="attention",
    label="Sink Heads",
    needs="attention",
    unit="percent",
    decimals=1,
    description="Percent of attention rows whose top target is the first token.",
)
def sink_head_ratio(attention: torch.Tensor) -> float:
    return _stats(attention)[2]
