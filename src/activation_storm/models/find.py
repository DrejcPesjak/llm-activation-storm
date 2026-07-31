from __future__ import annotations

import importlib
import pkgutil
import sys

from ..loaded_model import LoadedModel
from .base import ModelFile


# Only the stock TransformerLens set is built in. Every other model file in this
# folder is named `custom_*.py` and is picked up automatically, including the
# Gemma one that ships with the app -- so the path a user's own model takes is
# the same path an app model takes, and it is exercised on every start.
CUSTOM_PREFIX = "custom_"

# Files that were found but could not be used, from the last registry build.
_SKIPPED: list[tuple[str, str]] = []


def prefixed_name(source: str, model_id: str) -> str:
    """`tl:gpt2-small`, `custom:gemma-3-4b-it`.

    The prefix says where the model file came from, so a custom or hand-trimmed
    model can never be mistaken for a stock TransformerLens one -- in the model
    menu, in the log files, or anywhere else.
    """
    short_id = model_id.rsplit("/", 1)[-1]
    return f"{source}:{short_id}" if source == "custom" else f"{source}:{model_id}"


def find_custom_modules():
    """Import every `custom_*.py` in this folder.

    Returns the modules that loaded, and `(name, error)` for the ones that did
    not. A broken custom file never stops the others from working, and never
    stops the app from starting.
    """
    loaded = []
    failed: list[tuple[str, str]] = []

    package_path = sys.modules[__package__].__path__
    module_names = sorted(
        name for _finder, name, _is_pkg in pkgutil.iter_modules(package_path)
        if name.startswith(CUSTOM_PREFIX)
    )

    for module_name in module_names:
        try:
            module = importlib.import_module(f"{__package__}.{module_name}")
        except Exception as exc:  # a broken custom file must not break the rest
            failed.append((module_name, f"{type(exc).__name__}: {exc}"))
            continue
        if not hasattr(module, "build_model_files"):
            failed.append(
                (
                    module_name,
                    "no build_model_files() function, so there is nothing to add",
                )
            )
            continue
        loaded.append((module_name, module))

    return loaded, failed


def skipped_model_files() -> list[tuple[str, str]]:
    """The model files that were found but could not be used, and why.

    Kept from the last `build_registry()` so the app can say so on the page.
    Printing alone was not enough -- nobody reads the terminal the server
    happens to be running in.
    """
    return list(_SKIPPED)


def build_registry(loaded_model: LoadedModel | None = None) -> dict[str, ModelFile]:
    """Build the full model list, keyed by prefixed name."""
    loaded_model = loaded_model if loaded_model is not None else LoadedModel()
    registry: dict[str, ModelFile] = {}

    from .transformer_lens import build_model_files as build_tl_files

    builders = [("tl", build_tl_files)]

    # Everything else in this folder joins the list by being found, which is what
    # makes "add a model by adding one file" true.
    loaded, failed = find_custom_modules()
    _SKIPPED[:] = failed
    for module_name, error in failed:
        print(f"Skipped custom model file {module_name}.py: {error}")
    for module_name, module in loaded:
        builders.append(("custom", module.build_model_files))

    for source, build in builders:
        for model_id, make_file in build():
            name = prefixed_name(source, model_id)
            _add(registry, name, make_file(loaded_model, name), loaded_model)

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
