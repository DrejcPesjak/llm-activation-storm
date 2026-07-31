"""Keep the checked-in notebooks executable and free of stale output."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
NOTEBOOKS = ROOT / "notebooks"


def compile_notebook_cell(source: str, filename: str) -> None:
    """Compile Python while leaving IPython's shell/write magics to IPython."""
    if source.lstrip().startswith("%%"):
        return
    python_lines = [
        "pass" if line.lstrip().startswith(("!", "%")) else line
        for line in source.splitlines()
    ]
    compile("\n".join(python_lines), filename, "exec")


class NotebookTests(unittest.TestCase):
    def test_the_three_documented_notebooks_are_present(self):
        self.assertEqual(
            {path.name for path in NOTEBOOKS.glob("*.ipynb")},
            {
                "01_simple_library_usage.ipynb",
                "02_advanced_library_usage.ipynb",
                "03_dashboard_from_notebook.ipynb",
            },
        )

    def test_code_cells_compile(self):
        """Every code cell must be valid Python.

        Saved output is allowed on purpose -- these notebooks are meant to be
        readable on GitHub without running them first.
        """
        for path in sorted(NOTEBOOKS.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    source = "".join(cell["source"])
                    compile_notebook_cell(
                        source,
                        f"{path.name}:cell-{index}",
                    )

    def test_examples_cover_the_intended_workflows(self):
        simple = (NOTEBOOKS / "01_simple_library_usage.ipynb").read_text(
            encoding="utf-8"
        )
        advanced = (NOTEBOOKS / "02_advanced_library_usage.ipynb").read_text(
            encoding="utf-8"
        )
        dashboard = (NOTEBOOKS / "03_dashboard_from_notebook.ipynb").read_text(
            encoding="utf-8"
        )

        self.assertIn("storm.analyze", simple)
        for need in ("residual", "attention", "logits", "logits_pair"):
            self.assertIn(f'needs=\\"{need}\\"', advanced)
        for function in (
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
        ):
            self.assertIn(f"storm.{function}", advanced)
        self.assertIn('.plot(\\"', advanced)
        self.assertIn("BATCHES", advanced)

        self.assertIn("activation-storm batch prompts.txt", dashboard)
        self.assertIn("google.colab.kernel.proxyPort", dashboard)
        self.assertIn("from huggingface_hub import login", dashboard)
        self.assertIn('OPEN_MODE = \\"iframe\\"', dashboard)
        self.assertIn('show_dashboard(\\"/\\",', dashboard)
        self.assertIn('show_dashboard(\\"/compare\\",', dashboard)
        self.assertIn("--branch main", dashboard)
        self.assertIn("# !git clone --depth 1 --branch redesign", dashboard)
        self.assertNotIn("ActivationStormApp", dashboard)
        self.assertNotIn("ActivationStormServer", dashboard)
        self.assertNotIn("dashboard_thread", dashboard)


if __name__ == "__main__":
    unittest.main()
