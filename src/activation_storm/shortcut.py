"""The one-line version of the whole thing."""

from __future__ import annotations

from pathlib import Path

from . import running
from .metrics import compute_metrics
from .saving import save_run
from .types import RunMetrics


def analyze(
    model: str,
    prompt: str,
    *,
    log: bool = False,
    log_dir: str | Path = "logs",
    save_activations: bool = False,
    save_attention: bool = False,
) -> RunMetrics:
    """Load a model if needed, run one prompt, measure it, and tidy up.

    For when you just want the numbers. When you want the tensors themselves,
    use load_model() and run_prompt() instead and release them yourself.
    """
    loaded = running.current_model()
    if loaded is None or loaded.id != model:
        running.load_model(model)

    activations = running.run_prompt(prompt)
    try:
        measured = compute_metrics(activations)
        if log:
            save_run(
                measured,
                log_dir=log_dir,
                activations=activations if save_activations else None,
                save_attention=save_attention,
                source="library",
            )
        return measured
    finally:
        # Even when measuring or saving fails, the tensors go. They are the
        # biggest thing in memory by a long way.
        activations.release()
