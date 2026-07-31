from __future__ import annotations

import contextlib
import importlib
import sys
import unittest
from pathlib import Path
from unittest import mock

from transformers import AutoConfig
from transformer_lens.loading_from_pretrained import get_official_model_name

from activation_storm.loaded_model import LoadedModel
from activation_storm.saving import legacy_name
from activation_storm.models import find
from activation_storm.models.find import find_custom_modules, prefixed_name
from activation_storm.models.custom_gemma3_novision import Gemma3SmallModel
from activation_storm.models.transformer_lens import (
    PARALLEL_TL_STAGE_SEQUENCE,
    TL_MODEL_SPECS,
    TL_STAGE_SEQUENCE,
    TransformerLensModel,
)


WORKING_CUSTOM_FILE = '''
"""What someone adding their own model would write."""

from ..types import ModelInfo
from .base import ModelFile


class MyFinetune(ModelFile):
    model_id = "my-finetune"
    label = "My Finetune"

    def __init__(self, loaded_model, name):
        self.name = name

    def model_info(self):
        return ModelInfo(
            id=self.name,
            label=self.label,
            layer_count=4,
            layer_width=16,
            stage_sequence=["embeddings", "resid_after_mlp"],
        )

    def release(self):
        pass


def build_model_files():
    return [(MyFinetune.model_id, lambda loaded, name: MyFinetune(loaded, name))]
'''


@contextlib.contextmanager
def temporary_custom_file(source: str, module_name: str = "custom_for_test"):
    """Drop a file into models/ for the length of one test, then take it away."""
    path = Path(find.__file__).parent / f"{module_name}.py"
    path.write_text(source)
    full_name = f"activation_storm.models.{module_name}"
    try:
        importlib.invalidate_caches()
        yield path
    finally:
        path.unlink()
        sys.modules.pop(full_name, None)


class AdapterConfigTests(unittest.TestCase):
    def test_tl_model_specs_have_unique_ids_and_labels(self):
        model_ids = [spec.model_id for spec in TL_MODEL_SPECS]
        labels = [spec.label for spec in TL_MODEL_SPECS]
        self.assertEqual(len(model_ids), len(set(model_ids)))
        self.assertTrue(all(model_id for model_id in model_ids))
        self.assertTrue(all(label for label in labels))
        self.assertIn("pythia-160m", model_ids)
        self.assertIn("pythia-1b", model_ids)
        self.assertIn("pythia-2.8b", model_ids)

    def test_tl_model_specs_resolve_via_transformer_lens_alias_map(self):
        resolved = {spec.model_id: get_official_model_name(spec.model_id) for spec in TL_MODEL_SPECS}
        self.assertEqual(resolved["gpt2-small"], "gpt2")
        self.assertEqual(resolved["llama-7b"], "llama-7b-hf")
        self.assertEqual(resolved["qwen3-1.7b"], "Qwen/Qwen3-1.7B")
        self.assertEqual(resolved["gemma-3-1b-it"], "google/gemma-3-1b-it")

    def test_qwen_specs_require_remote_code_explicitly(self):
        qwen_specs = {spec.model_id: spec for spec in TL_MODEL_SPECS if spec.model_id.startswith("qwen")}
        self.assertTrue(qwen_specs["qwen-1.8b"].trust_remote_code)
        self.assertTrue(qwen_specs["qwen-1.8b-chat"].trust_remote_code)
        self.assertTrue(qwen_specs["qwen3-1.7b"].trust_remote_code)

    def test_gemma_dropdown_metadata_needs_no_huggingface_config_read(self):
        with mock.patch.object(AutoConfig, "from_pretrained") as read_config:
            model = Gemma3SmallModel(LoadedModel(), "custom:gemma-3-4b-it")
            info = model.model_info()

        read_config.assert_not_called()
        self.assertEqual((info.layer_count, info.layer_width), (34, 2560))

    def test_pythia_specs_mark_parallel_attention_mlp(self):
        pythia_specs = {spec.model_id: spec for spec in TL_MODEL_SPECS if spec.model_id.startswith("pythia")}
        self.assertTrue(pythia_specs["pythia-160m"].parallel_attn_mlp)
        self.assertTrue(pythia_specs["pythia-1b"].parallel_attn_mlp)
        self.assertTrue(pythia_specs["pythia-2.8b"].parallel_attn_mlp)


class TransformerLensStageTests(unittest.TestCase):
    def test_stage_sequence_is_reduced_for_parallel_models(self):
        parallel_spec = next(spec for spec in TL_MODEL_SPECS if spec.model_id == "pythia-160m")
        adapter = TransformerLensModel.__new__(TransformerLensModel)
        adapter._spec = parallel_spec
        self.assertEqual(adapter._stage_sequence(), PARALLEL_TL_STAGE_SEQUENCE)

    def test_stage_sequence_is_full_for_sequential_models(self):
        sequential_spec = next(spec for spec in TL_MODEL_SPECS if spec.model_id == "gpt2-small")
        adapter = TransformerLensModel.__new__(TransformerLensModel)
        adapter._spec = sequential_spec
        self.assertEqual(adapter._stage_sequence(), TL_STAGE_SEQUENCE)


class ModelNameTests(unittest.TestCase):
    def test_stock_models_are_prefixed_with_tl(self):
        self.assertEqual(prefixed_name("tl", "gpt2-small"), "tl:gpt2-small")
        self.assertEqual(
            prefixed_name("tl", "meta-llama/Llama-3.2-1B"),
            "tl:meta-llama/Llama-3.2-1B",
        )

    def test_custom_models_are_prefixed_and_shortened(self):
        self.assertEqual(
            prefixed_name("custom", "google/gemma-3-4b-it"),
            "custom:gemma-3-4b-it",
        )

    def test_prefixed_names_stay_unique_across_stock_models(self):
        names = [prefixed_name("tl", spec.model_id) for spec in TL_MODEL_SPECS]
        self.assertEqual(len(names), len(set(names)))


# The Gemma file ships with the app but is found the same way a user's own file
# is, so it turns up in every discovery result.
SHIPPED_CUSTOM_MODULE = "custom_gemma3_novision"


class CustomModelDiscoveryTests(unittest.TestCase):
    def loaded_names(self, loaded):
        return [name for name, _module in loaded]

    def test_the_model_file_that_ships_with_the_app_is_found(self):
        """Gemma goes through discovery too, so this path runs on every start."""
        loaded, failed = find_custom_modules()

        self.assertIn(SHIPPED_CUSTOM_MODULE, self.loaded_names(loaded))
        self.assertEqual(failed, [])

    def test_a_broken_custom_file_is_skipped_and_the_others_still_load(self):
        models_dir = Path(find.__file__).parent
        broken = models_dir / "custom_broken_for_test.py"
        broken.write_text("raise RuntimeError('deliberately broken')\n")
        try:
            loaded, failed = find_custom_modules()
        finally:
            broken.unlink()

        self.assertEqual(len(failed), 1)
        module_name, error = failed[0]
        self.assertEqual(module_name, "custom_broken_for_test")
        self.assertIn("deliberately broken", error)
        # the promise: one bad file does not take the good ones with it
        self.assertIn(SHIPPED_CUSTOM_MODULE, self.loaded_names(loaded))

    def test_a_dropped_in_model_file_shows_up_in_the_model_list(self):
        """Adding a model means adding one file. Nothing else."""
        with temporary_custom_file(WORKING_CUSTOM_FILE):
            loaded, failed = find_custom_modules()
            self.assertEqual(failed, [])
            self.assertIn("custom_for_test", self.loaded_names(loaded))

            registry = find.build_registry()

        self.assertIn("custom:my-finetune", registry)
        self.assertEqual(registry["custom:my-finetune"].model_info().label, "My Finetune")
        # and it disturbed neither the stock models nor the shipped custom one
        self.assertIn("tl:gpt2-small", registry)
        self.assertIn("custom:gemma-3-4b-it", registry)

    def test_a_file_with_nothing_to_add_is_reported_rather_than_ignored(self):
        with temporary_custom_file("VALUE = 1\n"):
            loaded, failed = find_custom_modules()

        self.assertEqual(len(failed), 1)
        self.assertIn("build_model_files", failed[0][1])
        self.assertIn(SHIPPED_CUSTOM_MODULE, self.loaded_names(loaded))


class LegacyNameTests(unittest.TestCase):
    """The 8 model ids that appear in the log files written before prefixes."""

    def test_bare_stock_ids_gain_the_tl_prefix(self):
        for old_id in (
            "qwen3-1.7b",
            "meta-llama/Llama-3.2-1B-Instruct",
            "pythia-160m",
            "gpt2-small",
            "gemma-3-1b-it",
            "pythia-1b",
            "qwen2.5-0.5b",
        ):
            with self.subTest(old_id=old_id):
                self.assertEqual(legacy_name(old_id), f"tl:{old_id}")

    def test_bare_gemma_id_maps_to_the_custom_model(self):
        self.assertEqual(legacy_name("google/gemma-3-4b-it"), "custom:gemma-3-4b-it")

    def test_already_prefixed_names_are_left_alone(self):
        self.assertEqual(legacy_name("tl:gpt2-small"), "tl:gpt2-small")
        self.assertEqual(legacy_name("custom:gemma-3-4b-it"), "custom:gemma-3-4b-it")


if __name__ == "__main__":
    unittest.main()
