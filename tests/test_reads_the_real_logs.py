"""Reads the log folder in this repository, not a made-up one.

Every other test builds its own fixtures, which means they all agree with
whatever shape the code currently writes. These read the files that already
exist on disk, written by older versions of this app, and are what actually
prove the old runs did not stop opening.

Skipped when there is no `logs/` folder, so a fresh clone is not broken by it.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from activation_storm.saving import read_runs


LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# The fewest runs this folder has ever held. Using the app adds more, which is
# normal, so this is a floor rather than an exact count -- what it guards against
# is runs quietly becoming unreadable, not runs being added.
MINIMUM_RUN_COUNT = 42
EXPECTED_MODEL_NAMES = {
    "custom:gemma-3-4b-it",
    "tl:gemma-3-1b-it",
    "tl:gpt2-small",
    # Written when the id was whatever TransformerLens was handed, so this one
    # kept its full path. The prefix is what matters for grouping.
    "tl:meta-llama/Llama-3.2-1B-Instruct",
    "tl:pythia-160m",
    "tl:pythia-1b",
    "tl:qwen2.5-0.5b",
    "tl:qwen3-1.7b",
}


@unittest.skipUnless(LOG_DIR.is_dir(), "no logs/ folder in this checkout")
class RealLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = read_runs(LOG_DIR)

    def test_every_saved_run_still_opens(self):
        self.assertGreaterEqual(len(self.runs), MINIMUM_RUN_COUNT)

    def test_every_run_can_be_told_apart_from_the_others(self):
        run_ids = [run.run_id for run in self.runs]
        self.assertEqual(len(set(run_ids)), len(run_ids))

    def test_every_model_name_carries_a_prefix(self):
        """Old files store bare ids. Without the mapping they would look like
        different models from today's runs and could not be compared with them."""
        for run in self.runs:
            with self.subTest(run=run.run_id):
                self.assertIn(":", run.model_name)
                self.assertIn(run.model_name.split(":", 1)[0], {"tl", "custom"})

    def test_the_models_are_the_ones_expected(self):
        self.assertTrue(
            {run.model_name for run in self.runs}.issubset(EXPECTED_MODEL_NAMES),
            "a model name appeared that this test does not know about",
        )

    def test_every_layer_of_every_run_has_all_eight_metrics(self):
        expected = {
            "layer_variance",
            "kurtosis",
            "top_energy_share",
            "participation_ratio",
            "mean_entropy",
            "sink_mass",
            "sink_head_ratio",
            "logit_shift_rms",
        }
        for run in self.runs:
            with self.subTest(run=run.run_id):
                self.assertTrue(run.layers, "a run with no layers")
                for layer in run.layers:
                    self.assertEqual(set(layer.metrics), expected)

    def test_the_numbers_are_real_numbers(self):
        """A reader that quietly turned everything into NaN would pass the
        shape checks above, so check one metric actually holds values."""
        for run in self.runs:
            with self.subTest(run=run.run_id):
                values = [layer.metrics["layer_variance"] for layer in run.layers]
                self.assertTrue(all(math.isfinite(value) for value in values))

    def test_old_runs_are_marked_as_coming_from_the_browser(self):
        for run in self.runs:
            with self.subTest(run=run.run_id):
                self.assertEqual(run.source, "gui")
                self.assertIsNone(run.batch_id)


if __name__ == "__main__":
    unittest.main()
