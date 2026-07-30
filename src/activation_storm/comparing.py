"""Read saved runs, align their depths, and compare their metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .saving import SavedRun, read_runs


DEPTH_GRID = tuple(index / 100 for index in range(101))


@dataclass(frozen=True)
class ComparisonSeries:
    depth: tuple[float, ...]
    mean: tuple[float, ...]
    spread: tuple[float, ...]


@dataclass(frozen=True)
class ComparisonGroup:
    model_name: str
    model_label: str
    layer_count: int
    runs: tuple[SavedRun, ...]
    metrics: dict[str, ComparisonSeries]


@dataclass(frozen=True)
class Comparison:
    mode: str
    metric_names: tuple[str, ...]
    group_a: ComparisonGroup
    group_b: ComparisonGroup | None = None
    difference: dict[str, tuple[float, ...]] | None = None

    def table(self, metric: str) -> dict[str, list[float]]:
        """Return one metric as dependency-free columns for quick inspection."""
        if metric not in self.group_a.metrics:
            available = ", ".join(self.metric_names) or "(none)"
            raise ValueError(
                f"Unknown comparison metric {metric!r}. Available: {available}"
            )
        series_a = self.group_a.metrics[metric]
        result = {
            "depth": list(series_a.depth),
            "mean": list(series_a.mean),
            "spread": list(series_a.spread),
        }
        if self.group_b is not None:
            series_b = self.group_b.metrics[metric]
            result.update(
                {
                    "group_b_mean": list(series_b.mean),
                    "group_b_spread": list(series_b.spread),
                    "difference": list((self.difference or {})[metric]),
                }
            )
        return result

    def to_dataframe(self):
        """Return one row per metric and relative-depth point."""
        import pandas

        rows = []
        for metric in self.metric_names:
            table = self.table(metric)
            for index, depth in enumerate(table["depth"]):
                row = {
                    "metric": metric,
                    "depth": depth,
                    "mean": table["mean"][index],
                    "spread": table["spread"][index],
                }
                if self.group_b is not None:
                    row.update(
                        {
                            "group_b_mean": table["group_b_mean"][index],
                            "group_b_spread": table["group_b_spread"][index],
                            "difference": table["difference"][index],
                        }
                    )
                rows.append(row)
        return pandas.DataFrame.from_records(rows)

    def plot(self, metric: str):
        """Draw a minimal matplotlib chart and return its axes."""
        try:
            from matplotlib import pyplot
        except ImportError as exc:
            raise ImportError(
                "Comparison.plot() requires matplotlib. "
                "Install it with `pip install matplotlib`."
            ) from exc

        table = self.table(metric)
        _figure, axes = pyplot.subplots()
        axes.plot(table["depth"], table["mean"], label="Group A")
        axes.fill_between(
            table["depth"],
            [
                mean - spread
                for mean, spread in zip(table["mean"], table["spread"])
            ],
            [
                mean + spread
                for mean, spread in zip(table["mean"], table["spread"])
            ],
            alpha=0.2,
        )
        if self.group_b is not None:
            axes.plot(
                table["depth"],
                table["group_b_mean"],
                label="Group B",
            )
            axes.fill_between(
                table["depth"],
                [
                    mean - spread
                    for mean, spread in zip(
                        table["group_b_mean"],
                        table["group_b_spread"],
                    )
                ],
                [
                    mean + spread
                    for mean, spread in zip(
                        table["group_b_mean"],
                        table["group_b_spread"],
                    )
                ],
                alpha=0.2,
            )
            axes.plot(
                table["depth"],
                table["difference"],
                linestyle="--",
                label="B − A",
            )
            axes.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
        axes.set(
            xlabel="Relative depth",
            ylabel=metric.replace("_", " ").title(),
            title=metric.replace("_", " ").title(),
        )
        axes.legend()
        return axes

    def to_dict(self) -> dict:
        payload = {
            "mode": self.mode,
            "group_a": _group_to_dict(self.group_a),
            "warnings": [],
        }
        if self.group_b is not None:
            payload["group_b"] = _group_to_dict(self.group_b)
        if self.difference is not None:
            payload["difference"] = _difference_to_dict(
                self.difference,
                self.group_a.metrics,
            )
        return payload


@dataclass(frozen=True)
class CompareRunSummary:
    run_id: str
    timestamp: str
    log_file: str
    model_id: str
    model_label: str
    prompt_mode: str
    layer_count: int
    prompt: str
    prompt_preview: str
    target_token: str
    metrics_layer_count: int
    source: str
    batch_id: str | None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "log_file": self.log_file,
            "model_id": self.model_id,
            "model_label": self.model_label,
            "prompt_mode": self.prompt_mode,
            "layer_count": self.layer_count,
            "prompt": self.prompt,
            "prompt_preview": self.prompt_preview,
            "target_token": self.target_token,
            "metrics_layer_count": self.metrics_layer_count,
            "source": self.source,
            "batch_id": self.batch_id,
        }


def compare_runs(
    runs: list[SavedRun],
    mode: str,
    group_b: list[SavedRun] | None = None,
) -> Comparison:
    """Compare saved runs on a shared 0-to-1 depth scale."""
    group_a_runs = list(runs)
    group_b_runs = None if group_b is None else list(group_b)

    if mode == "average":
        if group_b_runs is not None:
            raise ValueError("average does not take a second group.")
        _validate_group(group_a_runs, "Selection")
    elif mode == "two_runs":
        if group_b_runs is not None:
            raise ValueError("two_runs takes exactly two runs in its first argument.")
        if len(group_a_runs) != 2:
            raise ValueError("two_runs requires exactly two runs.")
        if len({run.model_name for run in group_a_runs}) != 1:
            raise ValueError("two_runs requires both runs to come from one model.")
        group_b_runs = [group_a_runs[1]]
        group_a_runs = [group_a_runs[0]]
    elif mode == "two_groups":
        _validate_group(group_a_runs, "Group A")
        if group_b_runs is None:
            raise ValueError("two_groups requires Group B.")
        _validate_group(group_b_runs, "Group B")
    else:
        raise ValueError(
            f"Unsupported comparison mode {mode!r}; "
            "expected average, two_runs or two_groups."
        )

    all_runs = group_a_runs + (group_b_runs or [])
    metric_names = _metric_names(all_runs)
    group_a_result = _build_group(group_a_runs, metric_names)
    group_b_result = (
        _build_group(group_b_runs, metric_names)
        if group_b_runs is not None
        else None
    )
    difference = (
        _build_difference(group_a_result, group_b_result, metric_names)
        if group_b_result is not None
        else None
    )
    return Comparison(
        mode=mode,
        metric_names=metric_names,
        group_a=group_a_result,
        group_b=group_b_result,
        difference=difference,
    )


class CompareStore:
    """The saved-run lookup used by the private browser routes."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir).expanduser()

    def load_runs(self) -> list[SavedRun]:
        runs = []
        for run in read_runs(self.log_dir):
            if not run.layers:
                continue
            try:
                datetime.fromisoformat(run.timestamp)
            except (TypeError, ValueError):
                continue
            runs.append(run)
        runs.sort(
            key=lambda run: (run.timestamp, run.log_file, run.run_id),
            reverse=True,
        )
        return runs

    def list_runs(self) -> list[CompareRunSummary]:
        return [_run_summary(run) for run in self.load_runs()]

    def compare(self, payload: dict) -> Comparison:
        mode = str(payload.get("mode", ""))
        by_id = {run.run_id: run for run in self.load_runs()}
        if mode in {"average", "two_runs"}:
            selected = self._resolve(by_id, payload.get("run_ids", []))
            return compare_runs(selected, mode)
        if mode == "two_groups":
            group_a = self._resolve(by_id, payload.get("group_a_run_ids", []))
            group_b = self._resolve(by_id, payload.get("group_b_run_ids", []))
            return compare_runs(group_a, mode, group_b)
        raise ValueError(
            f"Unsupported comparison mode {mode!r}; "
            "expected average, two_runs or two_groups."
        )

    @staticmethod
    def _resolve(by_id: dict[str, SavedRun], run_ids) -> list[SavedRun]:
        if not isinstance(run_ids, list):
            raise ValueError("run IDs must be a list.")
        deduped = list(dict.fromkeys(str(run_id) for run_id in run_ids))
        missing = [run_id for run_id in deduped if run_id not in by_id]
        if missing:
            raise ValueError(f"Unknown run_id values: {', '.join(missing)}")
        return [by_id[run_id] for run_id in deduped]


def _validate_group(runs: list[SavedRun], label: str) -> None:
    if not runs:
        raise ValueError(f"{label} must contain at least one run.")
    if len({run.model_name for run in runs}) != 1:
        raise ValueError(f"{label} must contain runs from exactly one model.")


def _metric_names(runs: list[SavedRun]) -> tuple[str, ...]:
    names: dict[str, None] = {}
    for run in runs:
        for layer in run.layers:
            for name in layer.metrics:
                names.setdefault(name, None)
    return tuple(names)


def _build_group(
    runs: list[SavedRun],
    metric_names: tuple[str, ...],
) -> ComparisonGroup:
    _validate_group(runs, "Selection")
    metrics = {
        name: _build_series(runs, name)
        for name in metric_names
    }
    first = runs[0]
    return ComparisonGroup(
        model_name=first.model_name,
        model_label=first.model_label,
        layer_count=first.layer_count,
        runs=tuple(runs),
        metrics=metrics,
    )


def _build_series(runs: list[SavedRun], metric_name: str) -> ComparisonSeries:
    means = []
    spreads = []
    for depth in DEPTH_GRID:
        samples = [_interpolate(run, metric_name, depth) for run in runs]
        means.append(_rounded(_mean(samples)))
        spreads.append(_rounded(_spread(samples)))
    return ComparisonSeries(
        depth=DEPTH_GRID,
        mean=tuple(means),
        spread=tuple(spreads),
    )


def _interpolate(run: SavedRun, metric_name: str, target_depth: float) -> float:
    points = sorted(
        (
            (_relative_depth(layer.layer, run.layer_count), layer.metrics.get(metric_name, math.nan))
            for layer in run.layers
        ),
        key=lambda point: point[0],
    )
    if not points:
        return math.nan
    if target_depth <= points[0][0]:
        return points[0][1]
    if target_depth >= points[-1][0]:
        return points[-1][1]

    for left, right in zip(points, points[1:]):
        if left[0] <= target_depth <= right[0]:
            if right[0] <= left[0]:
                return right[1]
            if not math.isfinite(left[1]) or not math.isfinite(right[1]):
                return math.nan
            ratio = (target_depth - left[0]) / (right[0] - left[0])
            return left[1] + ((right[1] - left[1]) * ratio)
    return math.nan


def _relative_depth(layer: int, layer_count: int) -> float:
    if layer_count <= 1:
        return 0.0
    return layer / (layer_count - 1)


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return math.nan
    return sum(finite) / len(finite)


def _spread(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return math.nan
    if len(finite) == 1:
        return 0.0
    mean = sum(finite) / len(finite)
    return math.sqrt(sum((value - mean) ** 2 for value in finite) / len(finite))


def _rounded(value: float) -> float:
    return round(value, 6) if math.isfinite(value) else math.nan


def _build_difference(
    group_a: ComparisonGroup,
    group_b: ComparisonGroup,
    metric_names: tuple[str, ...],
) -> dict[str, tuple[float, ...]]:
    result = {}
    for name in metric_names:
        values = []
        for value_a, value_b in zip(
            group_a.metrics[name].mean,
            group_b.metrics[name].mean,
        ):
            values.append(
                _rounded(value_b - value_a)
                if math.isfinite(value_a) and math.isfinite(value_b)
                else math.nan
            )
        result[name] = tuple(values)
    return result


def _prompt_preview(prompt: str, limit: int = 96) -> str:
    compact = " ".join(prompt.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 1].rstrip()}…"


def _run_summary(run: SavedRun) -> CompareRunSummary:
    return CompareRunSummary(
        run_id=run.run_id,
        timestamp=run.timestamp,
        log_file=run.log_file,
        model_id=run.model_name,
        model_label=run.model_label,
        prompt_mode=run.prompt_style,
        layer_count=run.layer_count,
        prompt=run.prompt,
        prompt_preview=_prompt_preview(run.prompt),
        target_token=run.target_token,
        metrics_layer_count=len(run.layers),
        source=run.source,
        batch_id=run.batch_id,
    )


def _group_to_dict(group: ComparisonGroup) -> dict:
    trends = {
        name: [
            {
                "relative_depth": round(depth, 4),
                "mean": mean,
                "std": spread,
            }
            for depth, mean, spread in zip(series.depth, series.mean, series.spread)
        ]
        for name, series in group.metrics.items()
    }
    return {
        "model": {
            "id": group.model_name,
            "label": group.model_label,
            "layer_count": group.layer_count,
        },
        "run_count": len(group.runs),
        "runs": [_run_summary(run).to_dict() for run in group.runs],
        "metric_trends": trends,
        "metric_summaries": {
            name: _series_summary(series.depth, series.mean)
            for name, series in group.metrics.items()
        },
    }


def _difference_to_dict(
    difference: dict[str, tuple[float, ...]],
    reference: dict[str, ComparisonSeries],
) -> dict:
    trends = {
        name: [
            {
                "relative_depth": round(depth, 4),
                "mean_delta": value,
            }
            for depth, value in zip(reference[name].depth, values)
        ]
        for name, values in difference.items()
    }
    return {
        "metric_trends": trends,
        "metric_summaries": {
            name: _difference_summary(reference[name].depth, values)
            for name, values in difference.items()
        },
    }


def _series_summary(depths: tuple[float, ...], values: tuple[float, ...]) -> dict:
    finite = [(depth, value) for depth, value in zip(depths, values) if math.isfinite(value)]
    if not finite:
        return _empty_summary()
    peak_depth, peak_value = max(finite, key=lambda point: point[1])
    return {
        "series_mean": _rounded(_mean([value for _depth, value in finite])),
        "peak_value": peak_value,
        "peak_depth": round(peak_depth, 4),
        "final_value": finite[-1][1],
    }


def _difference_summary(
    depths: tuple[float, ...],
    values: tuple[float, ...],
) -> dict:
    finite = [(depth, value) for depth, value in zip(depths, values) if math.isfinite(value)]
    if not finite:
        return {**_empty_summary(), "series_std": math.nan}
    peak_depth, peak_value = max(finite, key=lambda point: abs(point[1]))
    finite_values = [value for _depth, value in finite]
    return {
        "series_mean": _rounded(_mean(finite_values)),
        "series_std": _rounded(_spread(finite_values)),
        "peak_value": peak_value,
        "peak_depth": round(peak_depth, 4),
        "final_value": finite[-1][1],
    }


def _empty_summary() -> dict:
    return {
        "series_mean": math.nan,
        "peak_value": math.nan,
        "peak_depth": math.nan,
        "final_value": math.nan,
    }
