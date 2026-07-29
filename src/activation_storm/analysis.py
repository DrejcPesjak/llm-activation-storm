from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .activations import Activations
from .analysis_metrics import (
    compute_activation_kurtosis,
    compute_attention_entropy_metrics,
    compute_logit_shift_rms,
    compute_participation_ratio,
    compute_tensor_variance,
    compute_top_energy_share,
)
from .capture import top_logit_tokens
from .types import (
    ActivationMetrics,
    AttentionMetrics,
    ContributionMetrics,
    LayerAnalysis,
    LogitToken,
)


NOT_AVAILABLE = float("nan")


def build_layer_analysis(
    activations: Activations,
    project_to_logits: Callable[[torch.Tensor], torch.Tensor],
    decode_token: Callable[[int], str],
) -> list[LayerAnalysis]:
    """Turn one prompt's activations into per-layer numbers.

    Both model files used to carry their own near-identical copy of this. The only
    real difference was where the attention probabilities came from, and the
    Activations object now hides that.
    """
    target_position = activations.target_position
    previous_logits = project_to_logits(activations.embeddings()[target_position, :])

    layer_analysis: list[LayerAnalysis] = []
    for layer in activations.layer_numbers():
        residual = activations.residual(layer)
        residual_field = activations.selected(residual)
        current_logits = project_to_logits(residual[target_position, :])

        attention = activations.attention(layer)
        if attention is None:
            mean_entropy = sink_mass = sink_head_ratio = NOT_AVAILABLE
        else:
            mean_entropy, sink_mass, sink_head_ratio = compute_attention_entropy_metrics(attention)

        layer_analysis.append(
            LayerAnalysis(
                layer_index=layer,
                top_tokens=top_logit_tokens(current_logits, decode_token, LogitToken),
                activation_metrics=ActivationMetrics(
                    layer_variance=_round(compute_tensor_variance(residual_field)),
                    kurtosis=_round(compute_activation_kurtosis(residual_field)),
                    top_energy_share=_round(compute_top_energy_share(residual_field)),
                    participation_ratio=_round(compute_participation_ratio(residual_field)),
                ),
                attention_metrics=AttentionMetrics(
                    mean_entropy=_round(mean_entropy),
                    sink_mass=_round(sink_mass),
                    sink_head_ratio=_round(sink_head_ratio),
                ),
                contribution_metrics=ContributionMetrics(
                    logit_shift_rms=_round(compute_logit_shift_rms(current_logits, previous_logits)),
                ),
            ),
        )
        previous_logits = current_logits

    return layer_analysis


def _round(value: float) -> float:
    """Keep NaN as NaN -- round() on NaN is fine, but be explicit about it."""
    if math.isnan(value):
        return value
    return round(value, 6)
