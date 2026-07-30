from __future__ import annotations

import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from activation_storm.comparing import CompareStore, compare_runs
from activation_storm.saving import read_runs


def make_record(
    *,
    timestamp: str,
    model_id: str,
    model_label: str,
    prompt: str,
    values: list[float],
) -> dict:
    return {
        "timestamp": timestamp,
        "log_type": "metrics",
        "model": {
            "id": model_id,
            "label": model_label,
            "prompt_mode": "base",
            "layer_count": len(values),
            "layer_width": 4,
            "stage_sequence": ["embeddings", "attn_out", "resid_after_attn", "mlp_out", "resid_after_mlp"],
        },
        "request": {
            "prompt": prompt,
            "include_special_tokens": False,
        },
        "context": {
            "tokens": ["hello"],
            "target_position": 0,
            "target_token_id": 1,
            "target_token": "hello",
        },
        "metrics": {
            "layer_analysis": [
                {
                    "layer_index": index,
                    "top_tokens": [],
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
                    "contribution_metrics": {
                        "logit_shift_rms": value + 7,
                    },
                }
                for index, value in enumerate(values)
            ]
        },
    }


def make_version_2_record(
    *,
    timestamp: str,
    model_name: str,
    model_label: str,
    prompt: str,
    values: list[float],
    run_id: str = "run_2026-04-06_10-00-00_abc123",
    source: str = "gui",
    batch_id: str | None = None,
) -> dict:
    """The same run as make_record above, written the way it is written today."""
    return {
        "format_version": 2,
        "run_id": run_id,
        "timestamp": timestamp,
        "source": source,
        "batch_id": batch_id,
        "model": {
            "name": model_name,
            "label": model_label,
            "source": model_name.split(":", 1)[0],
            "layer_count": len(values),
            "layer_width": 4,
            "stage_names": ["embeddings", "resid_after_mlp"],
            "prompt_style": "base",
        },
        "prompt": {
            "text": prompt,
            "rendered": prompt,
            "tokens": ["hello"],
            "prompt_token_mask": [True],
            "target_position": 0,
            "target_token": "hello",
            "target_token_id": 1,
        },
        "layers": [
            {
                "layer": index,
                "metrics": {
                    "layer_variance": value,
                    "kurtosis": value + 1,
                    "top_energy_share": value + 2,
                    "participation_ratio": value + 3,
                    "mean_entropy": value + 4,
                    "sink_mass": value + 5,
                    "sink_head_ratio": value + 6,
                    "logit_shift_rms": value + 7,
                },
                "top_tokens": [],
            }
            for index, value in enumerate(values)
        ],
        "activations_file": None,
    }


class ComparingTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tempdir.name) / "logs"
        self.log_dir.mkdir()
        self.store = CompareStore(self.log_dir)

    def tearDown(self):
        self.tempdir.cleanup()

    def write_records(self, path_name: str, records: list[dict], *, malformed_line: str | None = None) -> None:
        path = self.log_dir / path_name
        lines = [json.dumps(record) for record in records]
        if malformed_line is not None:
            lines.append(malformed_line)
        path.write_text("\n".join(lines), encoding="utf-8")

    def test_list_runs_returns_newest_first_and_skips_invalid_lines(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="First prompt",
                    values=[1.0, 2.0],
                )
            ],
            malformed_line="{broken",
        )
        self.write_records(
            "metrics_2026-04-06_10-05.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:05:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Second prompt",
                    values=[3.0, 4.0],
                )
            ],
        )

        runs = self.store.list_runs()

        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0].prompt, "Second prompt")
        self.assertEqual(runs[0].run_id, "metrics_2026-04-06_10-05.jsonl:1")
        self.assertEqual(runs[1].run_id, "metrics_2026-04-06_10-00.jsonl:1")

    def test_average_returns_mean_and_std(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt one",
                    values=[1.0, 3.0],
                ),
                make_record(
                    timestamp="2026-04-06T10:01:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt two",
                    values=[3.0, 5.0],
                ),
            ],
        )

        result = self.store.compare(
            {
                "mode": "average",
                "run_ids": [
                    "metrics_2026-04-06_10-00.jsonl:1",
                    "metrics_2026-04-06_10-00.jsonl:2",
                ],
            }
        ).to_dict()

        series = result["group_a"]["metric_trends"]["layer_variance"]
        self.assertEqual(result["group_a"]["run_count"], 2)
        self.assertEqual(series[0]["mean"], 2.0)
        self.assertEqual(series[-1]["mean"], 4.0)
        self.assertEqual(series[0]["std"], 1.0)
        self.assertEqual(result["group_a"]["metric_summaries"]["layer_variance"]["final_value"], 4.0)

    def test_the_same_run_in_either_format_gives_the_same_numbers(self):
        """The one test that says the format change moved nothing on the page.

        The same values written the old way and the new way have to come out
        the other end identical, or every saved run silently shifted.
        """
        values = [1.0, 2.5, 4.0]
        old = make_record(
            timestamp="2026-04-06T10:00:00",
            model_id="gpt2-small",
            model_label="GPT-2 Small",
            prompt="Same prompt",
            values=values,
        )
        new = make_version_2_record(
            timestamp="2026-04-06T10:00:00",
            model_name="tl:gpt2-small",
            model_label="GPT-2 Small",
            prompt="Same prompt",
            values=values,
        )
        self.write_records("metrics_2026-04-06_10-00.jsonl", [old, new])

        runs = self.store.list_runs()
        self.assertEqual(len(runs), 2)
        # the old bare id gained a prefix, so both are the same model
        self.assertEqual({run.model_id for run in runs}, {"tl:gpt2-small"})

        trends = {}
        for run in runs:
            result = self.store.compare(
                {"mode": "average", "run_ids": [run.run_id]}
            ).to_dict()
            trends[run.run_id] = result["group_a"]["metric_trends"]

        first, second = trends.values()
        self.assertEqual(first, second)
        # and the values are real, not two matching sets of nothing
        self.assertEqual(first["layer_variance"][0]["mean"], 1.0)
        self.assertEqual(first["layer_variance"][-1]["mean"], 4.0)

    def test_a_run_written_before_a_metric_existed_does_not_break_the_average(self):
        """Old and new runs sit in the same folder, so missing keys are normal."""
        complete = make_record(
            timestamp="2026-04-06T10:00:00",
            model_id="model-a",
            model_label="Model A",
            prompt="Prompt one",
            values=[1.0, 3.0],
        )
        older = make_record(
            timestamp="2026-04-06T10:01:00",
            model_id="model-a",
            model_label="Model A",
            prompt="Prompt two",
            values=[3.0, 5.0],
        )
        for layer_entry in older["metrics"]["layer_analysis"]:
            del layer_entry["attention_metrics"]

        self.write_records("metrics_2026-04-06_10-00.jsonl", [complete, older])

        result = self.store.compare(
            {
                "mode": "average",
                "run_ids": [
                    "metrics_2026-04-06_10-00.jsonl:1",
                    "metrics_2026-04-06_10-00.jsonl:2",
                ],
            }
        ).to_dict()

        # the metric both runs have is averaged across both
        self.assertEqual(result["group_a"]["metric_trends"]["layer_variance"][0]["mean"], 2.0)
        # the one only the newer run has comes from that run alone, not zero
        self.assertEqual(result["group_a"]["metric_trends"]["mean_entropy"][0]["mean"], 5.0)

    def test_the_page_can_tell_which_batch_a_run_came_from(self):
        """The browser cannot see the files, so grouping has to travel in the
        JSON. This is what the batch filter will be built on."""
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_version_2_record(
                    timestamp="2026-04-06T10:00:00",
                    model_name="tl:gpt2-small",
                    model_label="GPT-2 Small",
                    prompt="from a batch",
                    values=[1.0, 2.0],
                    run_id="run_a",
                    source="batch",
                    batch_id="sweep-1",
                ),
                make_version_2_record(
                    timestamp="2026-04-06T10:01:00",
                    model_name="tl:gpt2-small",
                    model_label="GPT-2 Small",
                    prompt="from the browser",
                    values=[1.0, 2.0],
                    run_id="run_b",
                ),
            ],
        )

        by_id = {run.run_id: run for run in self.store.list_runs()}

        self.assertEqual(by_id["run_a"].source, "batch")
        self.assertEqual(by_id["run_a"].batch_id, "sweep-1")
        self.assertEqual(by_id["run_b"].source, "gui")
        self.assertIsNone(by_id["run_b"].batch_id)
        self.assertEqual(by_id["run_a"].to_dict()["batch_id"], "sweep-1")

    def test_two_groups_aligns_relative_depth_and_computes_difference(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt A",
                    values=[0.0, 10.0],
                ),
                make_record(
                    timestamp="2026-04-06T10:01:00",
                    model_id="model-b",
                    model_label="Model B",
                    prompt="Prompt B",
                    values=[0.0, 5.0, 10.0],
                ),
            ],
        )

        result = self.store.compare(
            {
                "mode": "two_groups",
                "group_a_run_ids": ["metrics_2026-04-06_10-00.jsonl:1"],
                "group_b_run_ids": ["metrics_2026-04-06_10-00.jsonl:2"],
            }
        ).to_dict()

        difference = result["difference"]["metric_trends"]["layer_variance"]
        self.assertEqual(difference[0]["mean_delta"], 0.0)
        self.assertEqual(difference[50]["mean_delta"], 0.0)
        self.assertEqual(difference[-1]["mean_delta"], 0.0)

    def test_two_runs_requires_same_model(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt A",
                    values=[1.0, 2.0],
                ),
                make_record(
                    timestamp="2026-04-06T10:01:00",
                    model_id="model-b",
                    model_label="Model B",
                    prompt="Prompt B",
                    values=[1.0, 2.0],
                ),
            ],
        )

        with self.assertRaisesRegex(ValueError, "one model"):
            self.store.compare(
                {
                    "mode": "two_runs",
                    "run_ids": [
                        "metrics_2026-04-06_10-00.jsonl:1",
                        "metrics_2026-04-06_10-00.jsonl:2",
                    ],
                }
            )

    def test_metric_names_come_from_saved_runs(self):
        record = make_version_2_record(
            timestamp="2026-04-06T10:00:00",
            model_name="tl:gpt2-small",
            model_label="GPT-2 Small",
            prompt="new metric",
            values=[1.0, 2.0],
        )
        record["layers"][0]["metrics"]["future_metric"] = 8.0
        record["layers"][1]["metrics"]["future_metric"] = 10.0
        self.write_records("metrics_2026-04-06_10-00.jsonl", [record])

        comparison = compare_runs(read_runs(self.log_dir), "average")

        self.assertIn("future_metric", comparison.metric_names)
        self.assertEqual(
            comparison.group_a.metrics["future_metric"].mean[-1],
            10.0,
        )

    def test_missing_metric_is_nan_instead_of_zero(self):
        record = make_version_2_record(
            timestamp="2026-04-06T10:00:00",
            model_name="tl:gpt2-small",
            model_label="GPT-2 Small",
            prompt="partial metric",
            values=[1.0, 2.0],
        )
        record["layers"][1]["metrics"]["last_layer_only"] = 4.0
        self.write_records("metrics_2026-04-06_10-00.jsonl", [record])

        comparison = compare_runs(read_runs(self.log_dir), "average")
        series = comparison.group_a.metrics["last_layer_only"]

        self.assertTrue(math.isnan(series.mean[0]))
        self.assertTrue(math.isnan(series.spread[0]))
        self.assertEqual(series.mean[-1], 4.0)
        self.assertEqual(series.spread[-1], 0.0)

    def test_compare_runs_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "Unsupported comparison mode"):
            compare_runs([], "unknown")

    def test_table_returns_plain_columns_and_rejects_unknown_metrics(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt",
                    values=[1.0, 3.0],
                )
            ],
        )
        result = compare_runs(read_runs(self.log_dir), "average")

        table = result.table("layer_variance")

        self.assertEqual(set(table), {"depth", "mean", "spread"})
        self.assertEqual((table["depth"][0], table["depth"][-1]), (0.0, 1.0))
        self.assertEqual((table["mean"][0], table["mean"][-1]), (1.0, 3.0))
        self.assertEqual(table["spread"], [0.0] * 101)
        with self.assertRaisesRegex(ValueError, "Available"):
            result.table("not_a_metric")

    def test_comparison_table_includes_group_b_and_difference(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="A",
                    values=[1.0, 2.0],
                ),
                make_record(
                    timestamp="2026-04-06T10:01:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="B",
                    values=[3.0, 4.0],
                ),
            ],
        )
        result = compare_runs(read_runs(self.log_dir), "two_runs")

        table = result.table("layer_variance")

        self.assertEqual(table["group_b_mean"][0], 3.0)
        self.assertEqual(table["difference"][0], 2.0)
        self.assertEqual(table["difference"][-1], 2.0)

    def test_to_dataframe_has_one_row_per_metric_and_depth(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt",
                    values=[1.0, 2.0],
                )
            ],
        )
        result = compare_runs(read_runs(self.log_dir), "average")

        frame = result.to_dataframe()

        self.assertEqual(len(frame), len(result.metric_names) * 101)
        self.assertEqual(
            list(frame.columns),
            ["metric", "depth", "mean", "spread"],
        )
        first = frame.iloc[0]
        self.assertEqual(first["metric"], "layer_variance")
        self.assertEqual(first["depth"], 0.0)

    def test_plot_has_a_clear_missing_dependency_error(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt",
                    values=[1.0, 2.0],
                )
            ],
        )
        result = compare_runs(read_runs(self.log_dir), "average")

        with mock.patch.dict(sys.modules, {"matplotlib": None}):
            with self.assertRaisesRegex(
                ImportError,
                "pip install matplotlib",
            ):
                result.plot("layer_variance")

    def test_plot_returns_the_axes(self):
        self.write_records(
            "metrics_2026-04-06_10-00.jsonl",
            [
                make_record(
                    timestamp="2026-04-06T10:00:00",
                    model_id="model-a",
                    model_label="Model A",
                    prompt="Prompt",
                    values=[1.0, 2.0],
                )
            ],
        )
        result = compare_runs(read_runs(self.log_dir), "average")
        axes = mock.Mock()
        pyplot = types.SimpleNamespace(
            subplots=mock.Mock(return_value=(mock.Mock(), axes)),
        )
        matplotlib = types.ModuleType("matplotlib")
        matplotlib.pyplot = pyplot

        with mock.patch.dict(
            sys.modules,
            {"matplotlib": matplotlib, "matplotlib.pyplot": pyplot},
        ):
            returned = result.plot("layer_variance")

        self.assertIs(returned, axes)
        axes.plot.assert_called_once()
        axes.fill_between.assert_called_once()


if __name__ == "__main__":
    unittest.main()
