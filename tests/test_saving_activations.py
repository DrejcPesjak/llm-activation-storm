"""Saving the raw tensors, not just the numbers measured from them."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy

from activation_storm.saving import save_run
from test_saving import fake_run


class FakeTensor:
    """Everything the writer is allowed to assume about a tensor.

    Written this way on purpose: it proves saving.py never needs to know what
    torch is, which is what keeps reading log files possible without it.
    """

    def __init__(self, values):
        self._values = numpy.asarray(values, dtype=numpy.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class FakeActivations:
    def __init__(self, *, layers=2, tokens=3, width=4, heads=2, with_attention=True):
        self._stages = {-1: {"embeddings": FakeTensor(numpy.ones((tokens, width)))}}
        for layer in range(layers):
            self._stages[layer] = {
                "attn_out": FakeTensor(numpy.full((tokens, width), layer + 0.5)),
                "resid_after_mlp": FakeTensor(numpy.full((tokens, width), layer + 1.5)),
            }
        self._attentions = None
        if with_attention:
            self._attentions = {
                layer: FakeTensor(numpy.full((heads, tokens, tokens), 0.25))
                for layer in range(layers)
            }

    def stages_for(self, layer):
        return dict(self._stages.get(layer, {}))

    def layer_numbers(self):
        return sorted(layer for layer in self._stages if layer >= 0)

    def attention(self, layer):
        if self._attentions is None:
            return None
        return self._attentions.get(layer)


class SavingActivationsTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tempdir.name) / "logs"

    def tearDown(self):
        self.tempdir.cleanup()

    def saved_record(self, path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8").strip().splitlines()[-1])

    def test_nothing_extra_is_written_unless_asked(self):
        path = save_run(fake_run(), log_dir=self.log_dir)

        self.assertIsNone(self.saved_record(path)["activations_file"])
        self.assertFalse((self.log_dir / "activations").exists())

    def test_the_log_line_points_at_the_file_that_was_written(self):
        path = save_run(
            fake_run(), log_dir=self.log_dir, activations=FakeActivations()
        )

        named = self.saved_record(path)["activations_file"]
        self.assertTrue(named.startswith("activations/"))
        self.assertTrue((self.log_dir / named).is_file())

    def test_every_captured_stage_is_in_the_file(self):
        path = save_run(
            fake_run(), log_dir=self.log_dir, activations=FakeActivations(layers=2)
        )

        with numpy.load(self.log_dir / self.saved_record(path)["activations_file"]) as data:
            self.assertEqual(
                sorted(data.files),
                [
                    "L00.attn_out",
                    "L00.resid_after_mlp",
                    "L01.attn_out",
                    "L01.resid_after_mlp",
                    "embeddings",
                ],
            )
            self.assertEqual(data["embeddings"].shape, (3, 4))
            self.assertEqual(data["L01.resid_after_mlp"][0][0], 2.5)

    def test_attention_is_left_out_unless_asked_for(self):
        path = save_run(
            fake_run(),
            log_dir=self.log_dir,
            activations=FakeActivations(),
            save_attention=True,
        )

        with numpy.load(self.log_dir / self.saved_record(path)["activations_file"]) as data:
            self.assertIn("L00.attention", data.files)
            self.assertEqual(data["L00.attention"].shape, (2, 3, 3))

    def test_asking_for_attention_that_was_never_captured_is_not_an_error(self):
        path = save_run(
            fake_run(),
            log_dir=self.log_dir,
            activations=FakeActivations(with_attention=False),
            save_attention=True,
        )

        with numpy.load(self.log_dir / self.saved_record(path)["activations_file"]) as data:
            self.assertNotIn("L00.attention", data.files)
            self.assertIn("L00.attn_out", data.files)

    def test_everything_is_stored_at_half_size(self):
        path = save_run(
            fake_run(),
            log_dir=self.log_dir,
            activations=FakeActivations(),
            save_attention=True,
        )

        with numpy.load(self.log_dir / self.saved_record(path)["activations_file"]) as data:
            for name in data.files:
                with self.subTest(array=name):
                    self.assertEqual(data[name].dtype, numpy.float16)

    def test_a_batch_run_names_its_tensor_file_after_the_batch(self):
        path = save_run(
            fake_run(),
            log_dir=self.log_dir,
            activations=FakeActivations(),
            source="batch",
            batch_id="sweep-1",
        )

        named = self.saved_record(path)["activations_file"]
        self.assertTrue(named.startswith("activations/sweep-1_run_"))
        self.assertTrue((self.log_dir / named).is_file())

    def test_two_runs_do_not_overwrite_each_other(self):
        """A counter in the file name would collide between batch workers."""
        first = save_run(fake_run("one"), log_dir=self.log_dir, activations=FakeActivations())
        save_run(fake_run("two"), log_dir=self.log_dir, activations=FakeActivations())

        lines = first.read_text(encoding="utf-8").strip().splitlines()
        named = [json.loads(line)["activations_file"] for line in lines]
        self.assertEqual(len(set(named)), 2)
        self.assertEqual(len(list((self.log_dir / "activations").iterdir())), 2)

    def test_a_failed_log_append_removes_the_unreferenced_tensor_file(self):
        with mock.patch(
            "activation_storm.saving.Path.open",
            side_effect=OSError("log is not writable"),
        ):
            with self.assertRaisesRegex(OSError, "not writable"):
                save_run(
                    fake_run(),
                    log_dir=self.log_dir,
                    activations=FakeActivations(),
                )

        activation_dir = self.log_dir / "activations"
        self.assertEqual(
            list(activation_dir.iterdir()) if activation_dir.exists() else [],
            [],
        )


class RealTensorTests(unittest.TestCase):
    """The same thing once with a real torch tensor, so the duck typing above
    is not just agreeing with itself."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tempdir.name) / "logs"

    def tearDown(self):
        self.tempdir.cleanup()

    def test_the_dtype_models_actually_run_in_can_be_saved(self):
        """Models load in bfloat16, which numpy cannot represent at all.

        Every other test here uses float32, so all of them passed while saving a
        real run raised TypeError. Only running a real model found it.
        """
        import torch

        from activation_storm.activations import Activations
        from activation_storm.types import ModelInfo

        activations = Activations(
            model=ModelInfo(
                id="tl:fake",
                label="Fake",
                layer_count=1,
                layer_width=4,
                stage_sequence=["embeddings", "resid_after_mlp"],
            ),
            prompt="hi",
            rendered_prompt="hi",
            tokens=["h", "i"],
            token_ids=[0, 1],
            prompt_token_mask=[True, True],
            positions=[0, 1],
            target_position=1,
            target_token="i",
            target_token_id=1,
            stages={
                -1: {"embeddings": torch.rand(2, 4, dtype=torch.bfloat16)},
                0: {"resid_after_mlp": torch.rand(2, 4, dtype=torch.bfloat16)},
            },
            attentions={0: torch.rand(2, 2, 2, dtype=torch.bfloat16)},
        )

        path = save_run(
            fake_run(),
            log_dir=self.log_dir,
            activations=activations,
            save_attention=True,
        )

        record = json.loads(path.read_text(encoding="utf-8").strip())
        with numpy.load(self.log_dir / record["activations_file"]) as data:
            self.assertEqual(sorted(data.files), ["L00.attention", "L00.resid_after_mlp", "embeddings"])
            self.assertEqual(data["embeddings"].dtype, numpy.float16)

    def test_a_real_activations_object_can_be_saved(self):
        import torch

        from activation_storm.activations import Activations
        from activation_storm.types import ModelInfo

        activations = Activations(
            model=ModelInfo(
                id="tl:fake",
                label="Fake",
                layer_count=2,
                layer_width=4,
                stage_sequence=["embeddings", "resid_after_mlp"],
            ),
            prompt="hi",
            rendered_prompt="hi",
            tokens=["h", "i"],
            token_ids=[0, 1],
            prompt_token_mask=[True, True],
            positions=[0, 1],
            target_position=1,
            target_token="i",
            target_token_id=1,
            stages={
                -1: {"embeddings": torch.rand(2, 4)},
                0: {"resid_after_mlp": torch.rand(2, 4)},
                1: {"resid_after_mlp": torch.rand(2, 4)},
            },
            attentions={0: torch.rand(2, 2, 2), 1: torch.rand(2, 2, 2)},
        )

        path = save_run(
            fake_run(),
            log_dir=self.log_dir,
            activations=activations,
            save_attention=True,
        )

        record = json.loads(path.read_text(encoding="utf-8").strip())
        with numpy.load(self.log_dir / record["activations_file"]) as data:
            self.assertEqual(
                sorted(data.files),
                ["L00.attention", "L00.resid_after_mlp", "L01.attention", "L01.resid_after_mlp", "embeddings"],
            )
            self.assertEqual(data["embeddings"].dtype, numpy.float16)
            numpy.testing.assert_allclose(
                data["L00.resid_after_mlp"],
                activations.stage(0, "resid_after_mlp").numpy().astype(numpy.float16),
            )


if __name__ == "__main__":
    unittest.main()
