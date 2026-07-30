"""Activation Storm -- look at what happens inside a language model, layer by layer.

    import activation_storm as storm

    storm.list_models()
    storm.load_model("tl:gpt2-small")          # slow, once, on purpose

    acts = storm.run_prompt("The capital of France is")
    acts.residual(5)                           # a real tensor, do your own maths
    acts.attention(5)

    numbers = storm.compute_metrics(acts)
    storm.save_run(numbers, log_dir="logs")

    acts.release()
    storm.unload_model()

Or the one-line version:

    numbers = storm.analyze("tl:gpt2-small", "The capital of France is")

The names below are the whole promise. The result objects are part of it too,
not only the functions -- their fields are what a saved run and a notebook both
read.

Nothing here is imported until it is used, so `import activation_storm` does not
load torch, look at model files, or touch the GPU.
"""

from __future__ import annotations

__all__ = [
    # models
    "list_models",
    "load_model",
    "unload_model",
    "current_model",
    "model_architecture",
    # running and measuring
    "run_prompt",
    "compute_metrics",
    "list_metrics",
    "analyze",
    # saving and reading
    "save_run",
    "read_runs",
    # the objects those hand back
    "Activations",
    "ModelInfo",
    "RunMetrics",
    "LayerNumbers",
    "TopToken",
    "SavedRun",
    "MetricInfo",
]

# compare_runs is missing on purpose. The comparing code still lives in
# cross_inspect.py and only the compare page calls it. It joins this list when
# that file is rewritten.


_WHERE = {
    "list_models": "running",
    "load_model": "running",
    "unload_model": "running",
    "current_model": "running",
    "model_architecture": "running",
    "run_prompt": "running",
    "compute_metrics": "metrics",
    "list_metrics": "metrics",
    "MetricInfo": "metrics",
    "analyze": "shortcut",
    "save_run": "saving",
    "read_runs": "saving",
    "SavedRun": "saving",
    "Activations": "activations",
    "ModelInfo": "types",
    "RunMetrics": "types",
    "LayerNumbers": "types",
    "TopToken": "types",
}


def __getattr__(name: str):
    """Fetch a public name from wherever it lives, the first time it is used.

    Doing it this way rather than importing everything at the top keeps
    `import activation_storm` instant, and keeps reading saved runs possible on
    a machine with no torch installed.
    """
    module_name = _WHERE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value  # only look it up once
    return value


def __dir__():
    return sorted(__all__)
