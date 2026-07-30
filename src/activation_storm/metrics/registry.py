from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields

import torch

from ..activations import Activations
from ..types import (
    ActivationMetrics,
    AttentionMetrics,
    ContributionMetrics,
    LayerAnalysis,
    LayerNumbers,
    RunMetrics,
)


NOT_AVAILABLE = float("nan")

# What a metric can ask to be handed. Each one is a plain tensor, so writing a
# metric never means learning an object model. If something in future needs
# different input, add a new kind here rather than passing the whole
# Activations object around.
NEEDS = {
    "residual",     # [tokens, width]        this layer's residual values
    "attention",    # [heads, tokens, tokens] this layer's attention probabilities
    "logits",       # [vocab]                 what this layer would predict next
    "logits_pair",  # two [vocab] tensors     this layer's and the previous one's
}

# The panels the numbers are shown in. The log file and the compare page both
# read their metric list from here.
GROUPS = ("activation", "attention", "contribution")

GROUP_FIELDS = {
    "activation": ActivationMetrics,
    "attention": AttentionMetrics,
    "contribution": ContributionMetrics,
}


@dataclass(frozen=True)
class MetricInfo:
    name: str
    group: str
    label: str
    needs: str
    function: Callable[..., float]

    def to_dict(self) -> dict:
        return {"name": self.name, "group": self.group, "label": self.label}


_REGISTRY: dict[str, MetricInfo] = {}


def metric(*, name: str, group: str, label: str, needs: str):
    """Register one metric.

    The function is handed exactly what it asked for in `needs`, and returns one
    number.
    """
    if needs not in NEEDS:
        raise ValueError(f"Metric {name!r} asks for {needs!r}; expected one of {sorted(NEEDS)}.")
    if group not in GROUPS:
        raise ValueError(f"Metric {name!r} is in group {group!r}; expected one of {GROUPS}.")

    known_fields = {field.name for field in fields(GROUP_FIELDS[group])}
    if name not in known_fields:
        # Until the log format stores metrics as a plain name-to-value mapping,
        # the set of metric names is fixed by the classes in types.py, because
        # the browser and the log file both expect exactly those fields. Fail
        # here with an explanation rather than deep inside a request.
        raise ValueError(
            f"Cannot add metric {name!r} yet. The {group!r} group currently only "
            f"accepts {sorted(known_fields)}, because the log format still stores "
            f"metrics in fixed fields rather than as a plain mapping. Adding new "
            f"metric names needs that change first."
        )

    def register(function: Callable[..., float]) -> Callable[..., float]:
        if name in _REGISTRY:
            raise ValueError(f"Two metrics are both called {name!r}.")
        _REGISTRY[name] = MetricInfo(
            name=name, group=group, label=label, needs=needs, function=function
        )
        return function

    return register


def list_metrics() -> list[MetricInfo]:
    """Every registered metric, grouped in the order the panels show them.

    Inside a group the order is the order the metrics were declared in, not
    alphabetical. That is deliberate: this order becomes the key order of the
    flat mapping, and therefore of the JSON that goes to the browser.
    """
    order = {info.name: position for position, info in enumerate(_REGISTRY.values())}
    return sorted(_REGISTRY.values(), key=lambda info: (GROUPS.index(info.group), order[info.name]))


def metric_names(group: str | None = None) -> list[str]:
    return [info.name for info in list_metrics() if group is None or info.group == group]


def needs_attention() -> bool:
    """Whether anything registered actually looks at the attention probabilities.

    Checked before the forward pass so capture can be skipped when nothing wants
    it.
    """
    return any(info.needs == "attention" for info in _REGISTRY.values())


def needs_logits() -> bool:
    return any(info.needs in ("logits", "logits_pair") for info in _REGISTRY.values())


def compute_metrics(activations: Activations) -> RunMetrics:
    """Run every registered metric over every layer.

    Takes the tensors, gives back plain numbers. The prompt and the tokens are
    copied across too, so the result still makes sense after the activations
    have been released.
    """
    previous_logits = activations.layer_logits(-1)

    layers: list[LayerNumbers] = []
    for layer in activations.layer_numbers():
        current_logits = activations.layer_logits(layer)
        values = _values_for_layer(
            activations=activations,
            layer=layer,
            current_logits=current_logits,
            previous_logits=previous_logits,
        )
        layers.append(
            LayerNumbers(
                layer=layer,
                metrics=values,
                top_tokens=activations.layer_top_tokens(layer),
            ),
        )
        previous_logits = current_logits

    return RunMetrics(
        model=activations.model,
        prompt=activations.prompt,
        rendered_prompt=activations.rendered_prompt,
        tokens=activations.tokens,
        prompt_token_mask=activations.prompt_token_mask,
        target_position=activations.target_position,
        target_token=activations.target_token,
        target_token_id=activations.target_token_id,
        layers=layers,
    )


def _values_for_layer(
    *,
    activations: Activations,
    layer: int,
    current_logits: torch.Tensor | None,
    previous_logits: torch.Tensor | None,
) -> dict[str, float]:
    """One flat name-to-number mapping for one layer."""
    residual = activations.selected(activations.residual(layer))
    attention = activations.attention(layer)

    values: dict[str, float] = {}
    for info in list_metrics():
        if info.needs == "residual":
            values[info.name] = _round(info.function(residual))
        elif info.needs == "attention":
            values[info.name] = (
                NOT_AVAILABLE if attention is None else _round(info.function(attention))
            )
        elif info.needs == "logits":
            values[info.name] = (
                NOT_AVAILABLE if current_logits is None else _round(info.function(current_logits))
            )
        else:  # logits_pair
            values[info.name] = (
                NOT_AVAILABLE
                if current_logits is None or previous_logits is None
                else _round(info.function(current_logits, previous_logits))
            )
    return values


def grouped_metrics(layer: LayerNumbers) -> dict:
    """Sort one layer's flat numbers back into the three panels.

    Temporary. The browser reads metrics as `entry[group][name]`, so the flat
    mapping has to be put back into groups before it goes out over HTTP. This
    goes away when the run page is rewritten.
    """
    grouped = {}
    for group, container in GROUP_FIELDS.items():
        names = metric_names(group)
        grouped[f"{group}_metrics"] = container(
            **{name: layer.metrics[name] for name in names}
        )
    return grouped


def to_layer_analysis(run_metrics: RunMetrics) -> list[LayerAnalysis]:
    """The grouped shape the web layer still expects. Temporary, see above."""
    return [
        LayerAnalysis(
            layer_index=layer.layer,
            top_tokens=layer.top_tokens,
            **grouped_metrics(layer),
        )
        for layer in run_metrics.layers
    ]


def _round(value: float) -> float:
    if math.isnan(value):
        return value
    return round(value, 6)
