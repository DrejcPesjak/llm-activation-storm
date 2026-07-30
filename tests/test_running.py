"""The model session a notebook drives.

No real model is loaded here. The point of these tests is the rules around
loading -- what happens before a model is loaded, what unloading does, and that
just listing models never puts one in memory.
"""

from __future__ import annotations

import unittest

from activation_storm import running
from activation_storm.loaded_model import LoadedModel
from activation_storm.types import ModelInfo


class StubModelFile:
    def __init__(self, name: str, loaded_model: LoadedModel):
        self.name = name
        self._loaded_model = loaded_model
        self.in_memory = False
        self.run_calls: list[tuple[str, bool, bool]] = []

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            id=self.name,
            label=self.name.upper(),
            layer_count=2,
            layer_width=4,
            stage_sequence=["embeddings", "resid_after_mlp"],
        )

    def load(self) -> None:
        with self._loaded_model.use(self.name):
            self.in_memory = True

    def architecture_text(self) -> str:
        with self._loaded_model.use(self.name):
            self.in_memory = True
            return f"{self.name} architecture"

    def run(self, prompt, *, include_attention=True, include_logits=True):
        self.run_calls.append((prompt, include_attention, include_logits))
        return f"activations for {prompt}"

    def release(self) -> None:
        self.in_memory = False


class RunningTests(unittest.TestCase):
    def setUp(self):
        self.loaded_model = LoadedModel()
        self.models = {}
        for name in ("tl:one", "tl:two"):
            model_file = StubModelFile(name, self.loaded_model)
            self.models[name] = model_file
            self.loaded_model.register(name, model_file.release)

        self.original_models = running._MODELS
        self.original_loaded = running._LOADED_MODEL
        running._MODELS = self.models
        running._LOADED_MODEL = self.loaded_model

    def tearDown(self):
        running._MODELS = self.original_models
        running._LOADED_MODEL = self.original_loaded

    def test_listing_models_does_not_put_any_of_them_in_memory(self):
        """A dropdown that loaded a model would freeze the machine."""
        described = running.list_models()

        self.assertEqual([info.id for info in described], ["tl:one", "tl:two"])
        self.assertIsNone(running.current_model())
        self.assertFalse(any(model.in_memory for model in self.models.values()))

    def test_loading_then_asking_what_is_loaded(self):
        described = running.load_model("tl:one")

        self.assertEqual(described.id, "tl:one")
        self.assertEqual(running.current_model().id, "tl:one")
        self.assertTrue(self.models["tl:one"].in_memory)

    def test_loading_a_second_model_frees_the_first(self):
        running.load_model("tl:one")
        running.load_model("tl:two")

        self.assertFalse(self.models["tl:one"].in_memory)
        self.assertTrue(self.models["tl:two"].in_memory)
        self.assertEqual(running.current_model().id, "tl:two")

    def test_unloading_frees_the_memory_and_forgets_the_model(self):
        running.load_model("tl:one")

        running.unload_model()

        self.assertFalse(self.models["tl:one"].in_memory)
        self.assertIsNone(running.current_model())

    def test_unloading_with_nothing_loaded_is_not_an_error(self):
        running.unload_model()
        running.unload_model()

        self.assertIsNone(running.current_model())

    def test_running_a_prompt_before_loading_says_so(self):
        """Better than a surprise two-minute wait in the middle of a notebook."""
        with self.assertRaises(ValueError) as caught:
            running.run_prompt("hello")

        self.assertIn("load_model", str(caught.exception))
        self.assertFalse(any(model.in_memory for model in self.models.values()))

    def test_a_prompt_goes_to_whichever_model_is_loaded(self):
        running.load_model("tl:two")

        result = running.run_prompt("hello", include_attention=False)

        self.assertEqual(result, "activations for hello")
        self.assertEqual(self.models["tl:two"].run_calls, [("hello", False, True)])
        self.assertEqual(self.models["tl:one"].run_calls, [])

    def test_an_unknown_model_name_lists_the_ones_that_exist(self):
        with self.assertRaises(ValueError) as caught:
            running.load_model("tl:nope")

        message = str(caught.exception)
        self.assertIn("tl:nope", message)
        self.assertIn("tl:one", message)

    def test_the_architecture_needs_a_loaded_model(self):
        with self.assertRaises(ValueError):
            running.model_architecture()

        running.load_model("tl:one")
        self.assertEqual(running.model_architecture(), "tl:one architecture")


if __name__ == "__main__":
    unittest.main()
