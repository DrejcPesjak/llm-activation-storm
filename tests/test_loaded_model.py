from __future__ import annotations

import threading
import unittest

from activation_storm.loaded_model import LoadedModel


class LoadedModelTests(unittest.TestCase):
    def test_activating_a_second_model_unloads_the_first(self):
        loaded_model = LoadedModel()
        resident = set()
        loaded_model.register("A", lambda: resident.discard("A"))
        loaded_model.register("B", lambda: resident.discard("B"))

        with loaded_model.use("A"):
            resident.add("A")
        with loaded_model.use("B"):
            resident.add("B")

        self.assertEqual(resident, {"B"})
        self.assertEqual(loaded_model.active_name, "B")

    def test_reusing_the_same_model_does_not_unload_it(self):
        loaded_model = LoadedModel()
        unloads = []
        loaded_model.register("A", lambda: unloads.append("A"))

        with loaded_model.use("A"):
            pass
        with loaded_model.use("A"):
            pass

        self.assertEqual(unloads, [])

    def test_a_failed_first_load_cleans_up_and_leaves_the_slot_empty(self):
        loaded_model = LoadedModel()
        resident = {"A"}
        loaded_model.register("A", lambda: resident.discard("A"))

        with self.assertRaisesRegex(RuntimeError, "load failed"):
            with loaded_model.use("A"):
                raise RuntimeError("load failed")

        self.assertEqual(resident, set())
        self.assertIsNone(loaded_model.active_name)

    def test_a_failed_replacement_does_not_claim_the_evicted_models_slot(self):
        loaded_model = LoadedModel()
        resident = {"A"}
        loaded_model.register("A", lambda: resident.discard("A"))
        loaded_model.register("B", lambda: resident.discard("B"))
        with loaded_model.use("A"):
            pass

        with self.assertRaisesRegex(RuntimeError, "load failed"):
            with loaded_model.use("B"):
                resident.add("B")
                raise RuntimeError("load failed")

        self.assertEqual(resident, set())
        self.assertIsNone(loaded_model.active_name)

    def test_a_model_cannot_be_unloaded_while_it_is_still_loading(self):
        """Two requests arriving together must not leave both models in memory.

        Before the lock, the previous model's unload callback ran outside the
        lock, so a second request could unload a model that was still loading.
        The first load then finished anyway and put its weights back, leaving
        both models resident and running the machine out of memory.

        This forces exactly that order: A claims the slot and is midway through
        loading when B arrives. With the lock, B waits its turn; without it, B
        evicts A and A finishes loading afterwards.
        """
        loaded_model = LoadedModel()
        resident = set()
        a_has_the_slot = threading.Event()
        a_was_evicted = threading.Event()

        def unload_a():
            resident.discard("A")
            a_was_evicted.set()

        loaded_model.register("A", unload_a)
        loaded_model.register("B", lambda: resident.discard("B"))

        def load_a():
            with loaded_model.use("A"):
                a_has_the_slot.set()
                # If B can evict us mid-load, this returns straight away. With
                # the lock held, B is stuck waiting and this times out instead.
                a_was_evicted.wait(timeout=0.3)
                resident.add("A")

        def load_b():
            a_has_the_slot.wait(timeout=2)
            with loaded_model.use("B"):
                resident.add("B")

        threads = [threading.Thread(target=load_a), threading.Thread(target=load_b)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        self.assertEqual(resident, {"B"}, "both models ended up in memory at once")
        self.assertEqual(loaded_model.active_name, "B")

    def test_unload_can_run_while_the_lock_is_already_held(self):
        """Evicting a model calls its unload callback, which asks for the lock again."""
        loaded_model = LoadedModel()
        unloaded = []

        def unload_a():
            with loaded_model.busy():
                unloaded.append("A")

        loaded_model.register("A", unload_a)
        with loaded_model.use("A"):
            pass
        with loaded_model.use("B"):
            pass

        self.assertEqual(unloaded, ["A"])


if __name__ == "__main__":
    unittest.main()
