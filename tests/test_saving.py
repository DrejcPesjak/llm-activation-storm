from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from activation_storm.saving import read_runs, save_run
from activation_storm.types import LayerNumbers, ModelInfo, RunMetrics, TopToken


def fake_run(prompt: str = "hello") -> RunMetrics:
    return RunMetrics(
        model=ModelInfo(
            id="tl:fake",
            label="Fake",
            layer_count=2,
            layer_width=4,
            stage_sequence=["embeddings", "resid_after_mlp"],
            prompt_mode="base",
        ),
        prompt=prompt,
        rendered_prompt=prompt,
        tokens=["hel", "lo"],
        prompt_token_mask=[True, True],
        target_position=1,
        target_token="lo",
        target_token_id=7,
        layers=[
            LayerNumbers(
                layer=index,
                metrics={"layer_variance": 1.0 + index, "kurtosis": 2.0 + index},
                top_tokens=[TopToken(token_id=1, token="world", logit=3.5)],
            )
            for index in range(2)
        ],
    )


class WritingTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tempdir.name) / "logs"

    def tearDown(self):
        self.tempdir.cleanup()

    def read_one(self, path: Path) -> dict:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        return json.loads(lines[0])

    def test_a_saved_run_has_everything_needed_to_read_it_back(self):
        path = save_run(fake_run(), log_dir=self.log_dir)

        record = self.read_one(path)
        self.assertEqual(record["format_version"], 2)
        self.assertTrue(record["run_id"].startswith("run_"))
        self.assertEqual(record["source"], "library")
        self.assertIsNone(record["batch_id"])
        self.assertIsNone(record["activations_file"])
        self.assertEqual(record["model"]["name"], "tl:fake")
        self.assertEqual(record["model"]["source"], "tl")
        self.assertEqual(record["prompt"]["text"], "hello")
        self.assertEqual(record["layers"][0]["metrics"], {"layer_variance": 1.0, "kurtosis": 2.0})

    def test_metrics_are_flat_so_a_new_name_needs_no_format_change(self):
        run = fake_run()
        run.layers[0].metrics["my_sparsity"] = 0.25

        record = self.read_one(save_run(run, log_dir=self.log_dir))

        self.assertEqual(record["layers"][0]["metrics"]["my_sparsity"], 0.25)

    def test_runs_in_one_session_go_to_one_file(self):
        first = save_run(fake_run("one"), log_dir=self.log_dir)
        second = save_run(fake_run("two"), log_dir=self.log_dir)

        self.assertEqual(first, second)
        lines = first.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[1])["prompt"]["text"], "two")

    def test_a_batch_gets_its_own_file_and_marks_every_line(self):
        path = save_run(
            fake_run(), log_dir=self.log_dir, source="batch", batch_id="sweep-1"
        )

        self.assertIn("sweep-1", path.name)
        self.assertTrue(path.name.endswith(".jsonl"))
        record = self.read_one(path)
        self.assertEqual(record["source"], "batch")
        self.assertEqual(record["batch_id"], "sweep-1")

    def test_a_batch_name_cannot_escape_the_log_folder(self):
        for bad_name in ("../evil", "a/b", "", "x" * 100, ".hidden", "a\\b"):
            with self.subTest(name=bad_name), self.assertRaises(ValueError):
                save_run(fake_run(), log_dir=self.log_dir, batch_id=bad_name)

        self.assertFalse(self.log_dir.exists(), "nothing should have been written")

    def test_an_unknown_source_is_refused(self):
        with self.assertRaises(ValueError):
            save_run(fake_run(), log_dir=self.log_dir, source="wat")

    def test_two_runs_never_share_an_id(self):
        save_run(fake_run("one"), log_dir=self.log_dir)
        path = save_run(fake_run("two"), log_dir=self.log_dir)

        ids = [
            json.loads(line)["run_id"]
            for line in path.read_text(encoding="utf-8").strip().splitlines()
        ]
        self.assertEqual(len(set(ids)), 2)


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tempdir.name) / "logs"
        self.log_dir.mkdir(parents=True)

    def tearDown(self):
        self.tempdir.cleanup()

    def write_lines(self, name: str, lines: list[str]) -> Path:
        path = self.log_dir / name
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def test_a_run_written_today_reads_back_unchanged(self):
        save_run(fake_run(), log_dir=self.log_dir, source="library")

        runs = read_runs(self.log_dir)

        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertTrue(run.run_id.startswith("run_"))
        self.assertEqual(run.source, "library")
        self.assertEqual(run.model_name, "tl:fake")
        self.assertEqual(run.prompt, "hello")
        self.assertEqual(run.target_token, "lo")
        self.assertEqual(run.layers[0].metrics["kurtosis"], 2.0)
        self.assertEqual(run.layers[0].top_tokens[0].token, "world")

    def test_a_record_missing_a_metric_still_loads(self):
        """A run written before a metric existed keeps the metrics it does have.

        The missing one is simply absent rather than filled in -- the compare
        page turns an absent key into not-a-number when it averages.
        """
        run = fake_run()
        del run.layers[0].metrics["kurtosis"]
        save_run(run, log_dir=self.log_dir)

        read_back = read_runs(self.log_dir)[0]

        self.assertEqual(read_back.layers[0].metrics["layer_variance"], 1.0)
        self.assertNotIn("kurtosis", read_back.layers[0].metrics)

    def test_a_bad_line_is_skipped_and_the_good_ones_around_it_survive(self):
        good = json.loads(
            save_run(fake_run("kept"), log_dir=self.log_dir)
            .read_text(encoding="utf-8")
            .strip()
        )
        self.write_lines(
            "metrics_2026-04-06_10-00.jsonl",
            [json.dumps(good), "{broken", "{}", "", json.dumps(good)],
        )

        runs = [run for run in read_runs(self.log_dir) if run.log_file.startswith("metrics_2026-04-06")]

        self.assertEqual(len(runs), 2)
        self.assertTrue(all(run.prompt == "kept" for run in runs))

    def test_only_metrics_jsonl_files_are_read(self):
        """There is a stray .log file in the real log folder. Leave it alone."""
        record = json.loads(
            save_run(fake_run(), log_dir=self.log_dir).read_text(encoding="utf-8").strip()
        )
        self.write_lines("metrics_2026-03-30_10-29.log", [json.dumps(record)])
        self.write_lines("notes.jsonl", [json.dumps(record)])
        self.write_lines("metrics_2026-04-06_10-00.jsonl", [json.dumps(record)])

        read_files = {run.log_file for run in read_runs(self.log_dir)}

        self.assertIn("metrics_2026-04-06_10-00.jsonl", read_files)
        self.assertNotIn("metrics_2026-03-30_10-29.log", read_files)
        self.assertNotIn("notes.jsonl", read_files)

    def test_a_missing_folder_is_not_an_error(self):
        self.assertEqual(read_runs(self.log_dir / "nowhere"), [])


if __name__ == "__main__":
    unittest.main()
