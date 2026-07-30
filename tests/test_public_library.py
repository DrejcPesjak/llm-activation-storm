"""What the package promises, and what it must not drag in."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")


def imports_torch(module_name: str) -> bool:
    """Import one module in a fresh process and say whether torch came with it."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import {module_name}, sys; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": SRC_DIR, "PATH": "/usr/bin:/bin"},
    )
    if result.returncode != 0:
        raise AssertionError(f"importing {module_name} failed: {result.stderr}")
    return result.stdout.strip() == "True"


class PublicNamesTests(unittest.TestCase):
    def test_every_promised_name_exists(self):
        import activation_storm

        for name in activation_storm.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(activation_storm, name))

    def test_the_promised_list_is_the_one_agreed(self):
        """A name leaving this list breaks somebody's notebook, so change it
        on purpose rather than by accident."""
        import activation_storm

        self.assertEqual(
            set(activation_storm.__all__),
            {
                "list_models",
                "load_model",
                "unload_model",
                "current_model",
                "model_architecture",
                "run_prompt",
                "compute_metrics",
                "list_metrics",
                "analyze",
                "save_run",
                "read_runs",
                "compare_runs",
                "Activations",
                "ModelInfo",
                "RunMetrics",
                "LayerNumbers",
                "TopToken",
                "SavedRun",
                "MetricInfo",
                "Comparison",
            },
        )

    def test_asking_for_something_that_is_not_promised_says_so(self):
        import activation_storm

        with self.assertRaises(AttributeError):
            activation_storm.definitely_not_a_function


class ImportWeightTests(unittest.TestCase):
    """The reading half has to work on a laptop with nothing installed."""

    def test_reading_saved_runs_does_not_need_torch(self):
        self.assertFalse(imports_torch("activation_storm.saving"))

    def test_the_compare_page_does_not_need_torch(self):
        self.assertFalse(imports_torch("activation_storm.comparing"))

    def test_importing_the_package_does_not_load_torch(self):
        """Naming a model must not cost two minutes and a GPU."""
        self.assertFalse(imports_torch("activation_storm"))

    def test_the_measuring_half_does_need_torch(self):
        """The opposite check, so the three above cannot pass by accident --
        e.g. if the import test itself were broken."""
        self.assertTrue(imports_torch("activation_storm.metrics"))


if __name__ == "__main__":
    unittest.main()
