from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str
    layer_count: int
    layer_width: int
    stage_sequence: list[str]
    prompt_mode: str = "base"
    default_prompt: str = "The capital of France is"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FlowStep:
    step_index: int
    layer: int
    stage: str
    stage_label: str
    rows: int
    cols: int
    scale: float
    pixels: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TopToken:
    token_id: int
    token: str
    logit: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LayerNumbers:
    """What every metric said about one layer.

    `metrics` is a plain name-to-number mapping rather than fixed fields, so a
    new metric is just a new key. Nothing here has to change to add one.
    """

    layer: int
    metrics: dict[str, float]
    top_tokens: list[TopToken]

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "metrics": dict(self.metrics),
            "top_tokens": [token.to_dict() for token in self.top_tokens],
        }


@dataclass(frozen=True)
class RunMetrics:
    """Everything measured about one prompt, with no tensors left in it.

    This is what gets written to a log file and what a notebook gets back. It
    carries its own copy of the prompt and the tokens so it stands on its own
    once the activations have been released.
    """

    model: ModelInfo
    prompt: str
    rendered_prompt: str
    tokens: list[str]
    prompt_token_mask: list[bool]
    target_position: int
    target_token: str
    target_token_id: int
    layers: list[LayerNumbers]
