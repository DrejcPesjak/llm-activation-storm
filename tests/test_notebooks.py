"""Keep the checked-in notebooks executable and free of stale output."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
NOTEBOOKS = ROOT / "notebooks"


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

    def test_code_cells_compile_and_have_no_saved_output(self):
        for path in sorted(NOTEBOOKS.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(notebook["nbformat"], 4)
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    source = "".join(cell["source"])
                    compile(source, f"{path.name}:cell-{index}", "exec")
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])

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
        self.assertIn("storm.save_run", advanced)
        self.assertIn("storm.compare_runs", advanced)
        self.assertIn("serve_kernel_port_as_iframe", dashboard)
        self.assertIn("serve_kernel_port_as_window", dashboard)
        self.assertIn("dashboard_server.shutdown", dashboard)


if __name__ == "__main__":
    unittest.main()
