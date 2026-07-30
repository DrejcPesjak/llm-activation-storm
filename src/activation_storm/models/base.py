from __future__ import annotations

from collections.abc import Callable

import torch

from ..activations import Activations
from ..capture import apply_logit_soft_cap
from ..types import ModelInfo, RunMetrics


DEFAULT_PROMPTS = {
    "base": "The capital of France is",
    "chat": "Who is the best basketball player of all time?",
}


def simple_logit_lens(
    hidden: torch.Tensor,
    *,
    unembed: Callable[[torch.Tensor], torch.Tensor],
    prepare: Callable[[torch.Tensor], torch.Tensor] | None = None,
    apply_norm: Callable[[torch.Tensor], torch.Tensor] | None = None,
    soft_cap: float | None = None,
) -> torch.Tensor:
    """Read one layer's hidden state as if it were the model's final output.

    Needs the model's own final norm and unembedding matrix, which is why this
    lives with the model files rather than with the metrics.

    The steps are separate arguments because the two backends genuinely differ,
    and the order changes the numbers:

    - `prepare` runs first. Gemma needs the values moved onto the unembedding
      matrix's device and dtype *before* the norm is applied.
    - `apply_norm` is skipped entirely for models that have no final norm.
    - `soft_cap` is applied last, and only some models have one.

    Takes `[width]`, gives back `[vocab]`.
    """
    residual = hidden.unsqueeze(0).unsqueeze(0)
    if prepare is not None:
        residual = prepare(residual)
    if apply_norm is not None:
        residual = apply_norm(residual)
    logits = unembed(residual)[0, 0, :]
    return apply_logit_soft_cap(logits, soft_cap)


class ModelFile:
    """What every model file has to provide.

    `model_id` is the bare name used to load the weights. It is NOT the name the
    rest of the app uses -- `find.py` puts a `tl:` or `custom:` prefix in front of
    it so you can always tell a stock TransformerLens model from a custom one.
    """

    model_id: str

    def model_info(self) -> ModelInfo:
        """Describe the model. Must not load any weights."""
        raise NotImplementedError

    def load(self) -> None:
        """Put the weights in memory, unloading whatever else was there.

        Slow on purpose and only ever done when asked. Nothing calls this when a
        page opens or a menu changes.
        """
        raise NotImplementedError

    def architecture_text(self) -> str:
        """The `print(model)` text. Loads the model if it is not already loaded."""
        raise NotImplementedError

    def run(
        self,
        prompt: str,
        *,
        include_attention: bool = True,
        include_logits: bool = True,
    ) -> Activations:
        """Run one prompt through the model and hand back the raw activations.

        Does no measuring. Set `include_attention` to False to skip capturing the
        attention probabilities when nothing is going to look at them. Set
        `include_logits` to False when nothing needs logit-lens values.
        """
        raise NotImplementedError

    def compute_metrics(self, activations: Activations) -> RunMetrics:
        """Turn activations from `run()` into per-layer numbers."""
        raise NotImplementedError

    def release(self) -> None:
        """Drop the weights and free the memory."""
        raise NotImplementedError
