from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from activation_storm.saving import legacy_name, read_runs, save_run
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


def version_1_record(
    *,
    timestamp: str = "2026-04-06T10:00:00",
    model_id: str = "gpt2-small",
    values: list[float] | None = None,
) -> dict:
    """The shape written before the format had a version number."""
    values = values if values is not None else [1.0, 2.0]
    return {
        "timestamp": timestamp,
        "log_type": "metrics",
        "model": {
            "id": model_id,
            "label": "GPT-2 Small",
            "prompt_mode": "base",
            "layer_count": len(values),
            "layer_width": 768,
            "stage_sequence": ["embeddings", "resid_after_mlp"],
        },
        "request": {"prompt": "old prompt", "include_special_tokens": False},
        "context": {
            "tokens": ["old"],
            "target_position": 0,
            "target_token_id": 1,
            "target_token": "old",
        },
        "metrics": {
            "layer_analysis": [
                {
                    "layer_index": index,
                    "top_tokens": [{"token_id": 5, "token": "x", "logit": 1.5}],
                    "activation_metrics": {
                        "layer_variance": value,
                        "kurtosis": value + 1,
                        "top_energy_share": value + 2,
                        "participation_ratio": value + 3,
                    },
                    "attention_metrics": {
                        "mean_entropy": value + 4,
                        "sink_mass": value + 5,
                        "sink_head_ratio": value + 6,
                    },
                    "contribution_metrics": {"logit_shift_rms": value + 7},
                }
                for index, value in enumerate(values)
            ]
        },
    }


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

    def test_an_old_file_reads_back_flat(self):
        self.write_lines(
            "metrics_2026-04-06_10-00.jsonl",
            [json.dumps(version_1_record())],
        )

        runs = read_runs(self.log_dir)

        self.assertEqual(len(runs), 1)
        run = runs[0]
        # No id was stored back then, so the file and line is the identity.
        self.assertEqual(run.run_id, "metrics_2026-04-06_10-00.jsonl:1")
        self.assertEqual(run.source, "gui")
        self.assertIsNone(run.batch_id)
        # the bare id gains today's prefix so it groups with new runs
        self.assertEqual(run.model_name, "tl:gpt2-small")
        self.assertEqual(run.layers[0].metrics["layer_variance"], 1.0)
        self.assertEqual(run.layers[0].metrics["sink_mass"], 6.0)
        self.assertEqual(run.layers[0].metrics["logit_shift_rms"], 8.0)

    def test_an_old_record_missing_a_group_reads_as_not_a_number(self):
        record = version_1_record()
        for layer_entry in record["metrics"]["layer_analysis"]:
            del layer_entry["attention_metrics"]
        self.write_lines("metrics_2026-04-06_10-00.jsonl", [json.dumps(record)])

        run = read_runs(self.log_dir)[0]

        self.assertNotEqual(run.layers[0].metrics["sink_mass"], run.layers[0].metrics["sink_mass"])
        self.assertEqual(run.layers[0].metrics["layer_variance"], 1.0)

    def test_a_bad_line_is_skipped_and_the_good_ones_around_it_survive(self):
        self.write_lines(
            "metrics_2026-04-06_10-00.jsonl",
            [
                json.dumps(version_1_record(timestamp="2026-04-06T10:00:00")),
                "{broken",
                "{}",
                "",
                json.dumps(version_1_record(timestamp="2026-04-06T10:02:00")),
            ],
        )

        runs = read_runs(self.log_dir)

        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0].run_id, "metrics_2026-04-06_10-00.jsonl:1")
        self.assertEqual(runs[1].run_id, "metrics_2026-04-06_10-00.jsonl:5")

    def test_only_metrics_jsonl_files_are_read(self):
        """There is a stray .log file in the real log folder. Leave it alone."""
        self.write_lines("metrics_2026-03-30_10-29.log", [json.dumps(version_1_record())])
        self.write_lines("notes.jsonl", [json.dumps(version_1_record())])
        self.write_lines("metrics_2026-04-06_10-00.jsonl", [json.dumps(version_1_record())])

        runs = read_runs(self.log_dir)

        self.assertEqual([run.log_file for run in runs], ["metrics_2026-04-06_10-00.jsonl"])

    def test_a_missing_folder_is_not_an_error(self):
        self.assertEqual(read_runs(self.log_dir / "nowhere"), [])

    def test_old_and_new_runs_of_one_model_end_up_with_the_same_name(self):
        """This is what lets an old run be compared against a new one."""
        self.write_lines(
            "metrics_2026-04-06_10-00.jsonl",
            [json.dumps(version_1_record(model_id="google/gemma-3-4b-it"))],
        )

        self.assertEqual(read_runs(self.log_dir)[0].model_name, "custom:gemma-3-4b-it")
        self.assertEqual(legacy_name("google/gemma-3-4b-it"), "custom:gemma-3-4b-it")


if __name__ == "__main__":
    unittest.main()
