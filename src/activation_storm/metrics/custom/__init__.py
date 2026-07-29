"""Your own metrics. One file per metric.

Adding one means writing a file in here. Deleting one means deleting the file.
They load again by themselves next time, because the files are simply there.

Each file is imported on its own, so a broken one shows up as an error next to
its name and every other metric keeps working.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys


def load_custom_metrics() -> list[tuple[str, str]]:
    """Import every metric file in this folder.

    Returns `(file name, error)` for the ones that failed. An empty list means
    everything loaded -- including the case where there is nothing to load.
    """
    failed: list[tuple[str, str]] = []
    package_path = sys.modules[__name__].__path__

    for _finder, module_name, _is_pkg in sorted(
        pkgutil.iter_modules(package_path), key=lambda entry: entry[1]
    ):
        try:
            importlib.import_module(f"{__name__}.{module_name}")
        except Exception as exc:  # one broken file must not break the rest
            failed.append((module_name, f"{type(exc).__name__}: {exc}"))

    return failed
