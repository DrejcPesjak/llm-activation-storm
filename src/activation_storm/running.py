"""Loading models and running prompts, for one process.

This is the way into the library from a script or a notebook. It keeps one model
list and one record of which model is in memory, both built the first time
something asks, so importing the package does not go looking at model files or
touch the GPU.

The library is deliberately more fine-grained than the web pages. Here you load
a model when you say so and get real tensors back; the pages can only do the
coarse version of the same thing, because they cannot send a tensor over HTTP.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .activations import Activations
from .loaded_model import LoadedModel
from .types import ModelInfo


_BUILD_LOCK = threading.Lock()
_MODELS: dict | None = None
_LOADED_MODEL = LoadedModel()


def models() -> dict:
    """Every model this install knows about, keyed by name. Loads no weights."""
    global _MODELS
    with _BUILD_LOCK:
        if _MODELS is None:
            # Imported here rather than at the top so that importing this module
            # stays cheap -- building the list pulls in torch.
            from .models.find import build_registry

            _MODELS = build_registry(_LOADED_MODEL)
        return _MODELS


def skipped_models() -> list[tuple[str, str]]:
    """Model files that were found but could not be used, and why."""
    models()  # make sure the list has been built at least once
    from .models.find import skipped_model_files

    return skipped_model_files()


def list_models() -> list[ModelInfo]:
    """Describe every model, without putting any of them in memory."""
    return [model_file.model_info() for model_file in models().values()]


def load_model(name: str) -> ModelInfo:
    """Put one model in memory, unloading whatever was there before.

    Slow -- ten seconds to a couple of minutes. That is why it is a thing you
    ask for rather than something that happens when you mention a model.
    """
    model_file = _model_file(name)
    model_file.load()
    return model_file.model_info()


def unload_model() -> None:
    """Free the GPU. Fine to call when nothing is loaded."""
    _LOADED_MODEL.unload_all()


def current_model() -> ModelInfo | None:
    """The model in memory right now, or None."""
    name = _LOADED_MODEL.active_name
    if name is None:
        return None
    return models()[name].model_info()


def model_architecture() -> str:
    """The loaded model printed out, layer by layer."""
    name = _require_loaded()
    return models()[name].architecture_text()


def run_prompt(
    prompt: str,
    *,
    include_attention: bool = True,
    include_logits: bool = True,
) -> Activations:
    """One prompt, one forward pass, all the activations it produced.

    Does no measuring. The tensors are yours; release them when you are done, or
    let them go out of scope.

    Raises if no model is loaded rather than quietly loading one -- a two-minute
    wait should never be a surprise. The web pages load on demand because there
    a click asked for it.
    """
    name = _require_loaded()
    return models()[name].run(
        prompt,
        include_attention=include_attention,
        include_logits=include_logits,
    )


@contextmanager
def prompt_session(
    prompt: str,
    *,
    include_attention: bool = True,
    include_logits: bool = True,
) -> Iterator[Activations]:
    """Keep one web run exclusive until its activation tensors are released.

    The public ``run_prompt`` function hands tensor ownership to its caller, so
    it cannot hold the process-wide model lock beyond the forward pass. The web
    layer performs more GPU-backed work before release and uses this context to
    prevent another request from loading a model into the same memory meanwhile.
    """
    with _LOADED_MODEL.busy():
        activations = run_prompt(
            prompt,
            include_attention=include_attention,
            include_logits=include_logits,
        )
        try:
            yield activations
        finally:
            activations.release()


def _model_file(name: str):
    known = models()
    if name not in known:
        raise ValueError(
            f"Unknown model {name!r}. Try one of: {', '.join(sorted(known))}"
        )
    return known[name]


def _require_loaded() -> str:
    name = _LOADED_MODEL.active_name
    if name is None:
        raise ValueError("No model is loaded. Call load_model(name) first.")
    return name
