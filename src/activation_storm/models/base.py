from __future__ import annotations

from ..activations import Activations
from ..types import LayerAnalysis, ModelInfo


DEFAULT_PROMPTS = {
    "base": "The capital of France is",
    "chat": "Who is the best basketball player of all time?",
}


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

    def architecture_text(self) -> str:
        """The `print(model)` text. Loads the model if it is not already loaded."""
        raise NotImplementedError

    def run(self, prompt: str, *, include_attention: bool = True) -> Activations:
        """Run one prompt through the model and hand back the raw activations.

        Does no measuring. Set `include_attention` to False to skip capturing the
        attention probabilities when nothing is going to look at them.
        """
        raise NotImplementedError

    def compute_metrics(self, activations: Activations) -> list[LayerAnalysis]:
        """Turn activations from `run()` into per-layer numbers."""
        raise NotImplementedError

    def release(self) -> None:
        """Drop the weights and free the memory."""
        raise NotImplementedError
