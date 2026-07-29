from __future__ import annotations

import threading
from collections.abc import Callable


class LoadedModel:
    """Remembers which model is currently in memory.

    Only one model fits in memory at a time, so loading a new one unloads the old
    one first. Model files register an unload callback when they are built.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._unload_callbacks: dict[str, Callable[[], None]] = {}
        self._active_name: str | None = None

    def register(self, name: str, unload_callback: Callable[[], None]) -> None:
        self._unload_callbacks[name] = unload_callback

    def activate(self, name: str) -> None:
        previous_name: str | None = None
        with self._lock:
            if self._active_name == name:
                return
            previous_name = self._active_name
            self._active_name = name

        if previous_name is not None:
            unload_callback = self._unload_callbacks.get(previous_name)
            if unload_callback is not None:
                unload_callback()
