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

from .registry import metric


def attention_entropy_metrics(attention_probs: torch.Tensor) -> tuple[float, float, float]:
    """Return entropy and first-token sink statistics for one attention tensor.

    The outputs are mean entropy, mean mass on token 0, and the fraction of
    attention rows whose top target is token 0, averaged over heads and query
    positions, following sink/entropy studies:
    https://proceedings.mlr.press/v202/zhai23a.html
    """

    probs = attention_probs.float().clamp_min(1e-12)
    if probs.ndim == 2:
        probs = probs.unsqueeze(1)
    if probs.ndim != 3:
        raise ValueError(f"Expected [heads, query, src] attention tensor, got shape {tuple(probs.shape)}")
    entropy = -(probs * probs.log()).sum(dim=-1)
    sink_mass_values = probs[..., 0]
    sink_heads = probs.argmax(dim=-1) == 0
    return (
        float(entropy.mean().item()),
        float(sink_mass_values.mean().item()),
        float(sink_heads.float().mean().item()),
    )


# Remembers the last tensor's numbers so the three metrics below share one pass.
# A weak reference, so holding this cannot keep a released tensor alive.
_last_tensor: weakref.ReferenceType | None = None
_last_stats: tuple[float, float, float] | None = None


def _stats(attention: torch.Tensor) -> tuple[float, float, float]:
    global _last_tensor, _last_stats
    if _last_tensor is not None and _last_stats is not None and _last_tensor() is attention:
        return _last_stats

    stats = attention_entropy_metrics(attention)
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
