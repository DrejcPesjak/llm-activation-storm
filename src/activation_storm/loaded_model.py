from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class LoadedModel:
    """Remembers which model is currently in memory.

    Only one model fits in memory at a time, so loading a new one unloads the old
    one first. Model files register an unload callback when they are built.

    Everything that touches a model -- loading it, running a prompt, printing its
    architecture, unloading it -- happens inside `use()`, which holds one lock for
    the whole operation. Without that, two requests arriving at the same time can
    end up with both models loaded at once and run the machine out of memory.
    """

    def __init__(self) -> None:
        # Reentrant: evicting a model calls its unload callback, and that callback
        # asks for the same lock.
        self._lock = threading.RLock()
        self._unload_callbacks: dict[str, Callable[[], None]] = {}
        self._active_name: str | None = None

    def register(self, name: str, unload_callback: Callable[[], None]) -> None:
        self._unload_callbacks[name] = unload_callback

    @contextmanager
    def use(self, name: str) -> Iterator[None]:
        """Make `name` the model in memory, and keep it that way for the block."""
        with self._lock:
            switched = self._active_name != name
            self._evict_other(name)
            try:
                yield
            except BaseException:
                # A failed first load must not leave a name claiming the slot.
                # The previous model has already been evicted, so the honest
                # state is empty. Its callback also cleans up partially loaded
                # weights or tokenizers.
                if switched:
                    self._active_name = None
                    unload_callback = self._unload_callbacks.get(name)
                    if unload_callback is not None:
                        try:
                            unload_callback()
                        except Exception:
                            pass
                raise

    @contextmanager
    def busy(self) -> Iterator[None]:
        """Hold the lock without changing which model is active (used by unload)."""
        with self._lock:
            yield

    def unload_all(self) -> None:
        """Free whatever is in memory. Doing this with nothing loaded is fine."""
        with self._lock:
            previous_name = self._active_name
            if previous_name is None:
                return
            # Forget it first, so a callback that asks what is active gets an
            # honest answer even if it fails part way through.
            self._active_name = None
            unload_callback = self._unload_callbacks.get(previous_name)
            if unload_callback is not None:
                unload_callback()

    @property
    def active_name(self) -> str | None:
        with self._lock:
            return self._active_name

    def _evict_other(self, name: str) -> None:
        if self._active_name == name:
            return

        previous_name = self._active_name
        if previous_name is not None:
            unload_callback = self._unload_callbacks.get(previous_name)
            if unload_callback is not None:
                unload_callback()

        self._active_name = name
