from __future__ import annotations

import math

from .activations import Activations
from .analysis_metrics import (
    compute_activation_kurtosis,
    compute_attention_entropy_metrics,
    compute_logit_shift_rms,
    compute_participation_ratio,
    compute_tensor_variance,
    compute_top_energy_share,
)
from .types import (
    ActivationMetrics,
    AttentionMetrics,
    ContributionMetrics,
    LayerAnalysis,
)


NOT_AVAILABLE = float("nan")


def build_layer_analysis(activations: Activations) -> list[LayerAnalysis]:
    """Turn one prompt's activations into per-layer numbers.

    Both model files used to carry their own near-identical copy of this. The
    differences were where the attention probabilities came from and how the
    model reads a hidden state as logits. Both now happen during the run, so this
    only has to read plain tensors.
    """
    previous_logits = activations.layer_logits(-1)

    layer_analysis: list[LayerAnalysis] = []
    for layer in activations.layer_numbers():
        residual_field = activations.selected(activations.residual(layer))
        current_logits = activations.layer_logits(layer)

        attention = activations.attention(layer)
        if attention is None:
            mean_entropy = sink_mass = sink_head_ratio = NOT_AVAILABLE
        else:
            mean_entropy, sink_mass, sink_head_ratio = compute_attention_entropy_metrics(attention)

        if current_logits is None or previous_logits is None:
            logit_shift_rms = NOT_AVAILABLE
        else:
            logit_shift_rms = compute_logit_shift_rms(current_logits, previous_logits)

        layer_analysis.append(
            LayerAnalysis(
                layer_index=layer,
                top_tokens=activations.layer_top_tokens(layer),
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
                    logit_shift_rms=_round(logit_shift_rms),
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
