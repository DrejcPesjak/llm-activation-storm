from __future__ import annotations

import importlib
import pkgutil
import sys

from ..loaded_model import LoadedModel
from .base import ModelFile


# Built-in model files are listed here on purpose rather than discovered, so the
# stock set of models is always the same and always in the same order.
BUILTIN_MODULES = ("transformer_lens", "gemma3_small")

# Anything else in this folder called `custom_*.py` is picked up automatically.
CUSTOM_PREFIX = "custom_"


def prefixed_name(source: str, model_id: str) -> str:
    """`tl:gpt2-small`, `custom:gemma-3-4b-it`.

    The prefix says where the model file came from, so a custom or hand-trimmed
    model can never be mistaken for a stock TransformerLens one -- in the model
    menu, in the log files, or anywhere else.
    """
    short_id = model_id.rsplit("/", 1)[-1]
    return f"{source}:{short_id}" if source == "custom" else f"{source}:{model_id}"


def find_custom_modules() -> tuple[list[str], list[tuple[str, str]]]:
    """Import every `custom_*.py` in this folder.

    Returns the module names that loaded, and `(name, error)` for the ones that
    did not. A broken custom file never stops the others from working, and never
    stops the app from starting.
    """
    loaded: list[str] = []
    failed: list[tuple[str, str]] = []

    package_path = sys.modules[__package__].__path__
    module_names = sorted(
        name for _finder, name, _is_pkg in pkgutil.iter_modules(package_path)
        if name.startswith(CUSTOM_PREFIX)
    )

    for module_name in module_names:
        try:
            importlib.import_module(f"{__package__}.{module_name}")
        except Exception as exc:  # a broken custom file must not break the rest
            failed.append((module_name, f"{type(exc).__name__}: {exc}"))
            continue
        loaded.append(module_name)

    return loaded, failed


def build_registry(loaded_model: LoadedModel | None = None) -> dict[str, ModelFile]:
    """Build the full model list, keyed by prefixed name."""
    loaded_model = loaded_model if loaded_model is not None else LoadedModel()
    registry: dict[str, ModelFile] = {}

    from .gemma3_small import build_model_files as build_gemma_files
    from .transformer_lens import build_model_files as build_tl_files

    for source, build in (("tl", build_tl_files), ("custom", build_gemma_files)):
        for model_id, make_file in build():
            name = prefixed_name(source, model_id)
            _add(registry, name, make_file(loaded_model, name), loaded_model)

    _loaded_modules, failed = find_custom_modules()
    for module_name, error in failed:
        print(f"Skipped custom model file {module_name}.py: {error}")

    return registry


def _add(
    registry: dict[str, ModelFile],
    name: str,
    model_file: ModelFile,
    loaded_model: LoadedModel,
) -> None:
    if name in registry:
        raise ValueError(f"Two model files both claim the name {name!r}.")
    registry[name] = model_file
    loaded_model.register(name, model_file.release)
