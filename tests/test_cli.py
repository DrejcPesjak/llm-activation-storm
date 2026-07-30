from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from activation_storm import cli
from activation_storm.types import LayerNumbers, ModelInfo, RunMetrics


def measured(prompt: str) -> RunMetrics:
    return RunMetrics(
        model=ModelInfo(
            id="tl:fake",
            label="Fake",
            layer_count=1,
            layer_width=2,
            stage_sequence=["embeddings", "resid_after_mlp"],
        ),
        prompt=prompt,
        rendered_prompt=prompt,
        tokens=[prompt],
        prompt_token_mask=[True],
        target_position=0,
        target_token=prompt,
        target_token_id=1,
        layers=[LayerNumbers(layer=0, metrics={"score": 1.0}, top_tokens=[])],
    )


class FakeActivations:
    def __init__(self, prompt: str):
        self.prompt = prompt
        self.released = False

    def release(self):
        self.released = True


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.prompts = self.root / "prompts.txt"

    def tearDown(self):
        self.tempdir.cleanup()

    def run_cli(self, arguments):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_a_subcommand_is_required(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            cli.main([])
        self.assertEqual(caught.exception.code, 2)

    def test_serve_forwards_every_option(self):
        with mock.patch("activation_storm.web.server.run_server") as run_server:
            code = cli.main(
                [
                    "serve",
                    "--host",
                    "localhost",
                    "--port",
                    "8123",
                    "--log-dir",
                    "other-logs",
                    "--disable-logging",
                ]
            )

        self.assertEqual(code, 0)
        run_server.assert_called_once_with(
            host="localhost",
            port=8123,
            log_dir="other-logs",
            enable_logging=False,
        )

    def test_batch_skips_comments_continues_after_errors_and_unloads(self):
        self.prompts.write_text(
            "# heading\nfirst\n\n  second  \nthird\n",
            encoding="utf-8",
        )
        first = FakeActivations("first")
        third = FakeActivations("third")

        with (
            mock.patch("activation_storm.running.load_model") as load_model,
            mock.patch(
                "activation_storm.running.run_prompt",
                side_effect=[first, RuntimeError("bad prompt"), third],
            ) as run_prompt,
            mock.patch("activation_storm.running.unload_model") as unload_model,
            mock.patch(
                "activation_storm.metrics.compute_metrics",
                side_effect=lambda acts: measured(acts.prompt),
            ),
            mock.patch("activation_storm.metrics.needs_attention", return_value=True),
            mock.patch("activation_storm.metrics.needs_logits", return_value=True),
            mock.patch(
                "activation_storm.saving.save_run",
                return_value=self.root / "metrics.jsonl",
            ) as save_run,
        ):
            code, stdout, stderr = self.run_cli(
                [
                    "batch",
                    str(self.prompts),
                    "--model",
                    "tl:fake",
                    "--name",
                    "sweep-1",
                ]
            )

        self.assertEqual(code, 1)
        load_model.assert_called_once_with("tl:fake")
        unload_model.assert_called_once_with()
        self.assertEqual(
            [call.args[0] for call in run_prompt.call_args_list],
            ["first", "second", "third"],
        )
        self.assertTrue(first.released)
        self.assertTrue(third.released)
        self.assertEqual(save_run.call_count, 2)
        self.assertIn("line 4 failed", stderr)
        self.assertIn("processed 3, saved 2, failed 1", stdout)

    def test_batch_writes_real_batch_records(self):
        self.prompts.write_text("one\ntwo\n", encoding="utf-8")
        activations = [FakeActivations("one"), FakeActivations("two")]
        log_dir = self.root / "logs"

        with (
            mock.patch("activation_storm.running.load_model"),
            mock.patch(
                "activation_storm.running.run_prompt",
                side_effect=activations,
            ),
            mock.patch("activation_storm.running.unload_model"),
            mock.patch(
                "activation_storm.metrics.compute_metrics",
                side_effect=lambda acts: measured(acts.prompt),
            ),
            mock.patch("activation_storm.metrics.needs_attention", return_value=False),
            mock.patch("activation_storm.metrics.needs_logits", return_value=False),
        ):
            code, _stdout, _stderr = self.run_cli(
                [
                    "batch",
                    str(self.prompts),
                    "--model",
                    "tl:fake",
                    "--name",
                    "nightly",
                    "--log-dir",
                    str(log_dir),
                ]
            )

        self.assertEqual(code, 0)
        log_file = next(log_dir.glob("metrics_*_nightly.jsonl"))
        records = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([record["prompt"]["text"] for record in records], ["one", "two"])
        self.assertTrue(all(record["source"] == "batch" for record in records))
        self.assertTrue(all(record["batch_id"] == "nightly" for record in records))
        self.assertTrue(all(acts.released for acts in activations))

    def test_raw_flag_is_forwarded_to_capture_and_saving(self):
        self.prompts.write_text("one\n", encoding="utf-8")
        activations = FakeActivations("one")

        with (
            mock.patch("activation_storm.running.load_model"),
            mock.patch(
                "activation_storm.running.run_prompt",
                return_value=activations,
            ) as run_prompt,
            mock.patch("activation_storm.running.unload_model"),
            mock.patch(
                "activation_storm.metrics.compute_metrics",
                return_value=measured("one"),
            ),
            mock.patch("activation_storm.metrics.needs_attention", return_value=False),
            mock.patch("activation_storm.metrics.needs_logits", return_value=True),
            mock.patch(
                "activation_storm.saving.save_run",
                return_value=self.root / "metrics.jsonl",
            ) as save_run,
        ):
            code, _stdout, _stderr = self.run_cli(
                [
                    "batch",
                    str(self.prompts),
                    "--model",
                    "tl:fake",
                    "--name",
                    "raw",
                    "--save-activations",
                ]
            )

        self.assertEqual(code, 0)
        run_prompt.assert_called_once_with(
            "one",
            include_attention=True,
            include_logits=True,
        )
        self.assertIs(save_run.call_args.kwargs["activations"], activations)
        self.assertTrue(save_run.call_args.kwargs["save_attention"])

    def test_invalid_or_empty_input_returns_two_without_loading(self):
        self.prompts.write_text("# no prompts\n\n", encoding="utf-8")
        with mock.patch("activation_storm.running.load_model") as load_model:
            code, _stdout, stderr = self.run_cli(
                [
                    "batch",
                    str(self.prompts),
                    "--model",
                    "tl:fake",
                    "--name",
                    "../bad",
                ]
            )

        self.assertEqual(code, 2)
        load_model.assert_not_called()
        self.assertIn("Batch name", stderr)


if __name__ == "__main__":
    unittest.main()
