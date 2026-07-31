"""Rewrite old log files in the current format.

Version 1 records had no `format_version`, nested their metrics in three groups,
and stored bare model ids with no `tl:` / `custom:` prefix. This turns them into
version 2 records so the app only has to understand one shape.

It reads nothing from `activation_storm` on purpose. The reader this replaces is
deleted in the same commit, and a migration script should keep working even when
the code around it has moved on.

Nothing is recomputed -- the numbers are already in the file. Two fields simply
did not exist in version 1 and come out as null:

  rendered_prompt     what the chat template produced
  prompt_token_mask   which tokens were the user's own text

Neither is read back by the reader or the compare page, so nothing is lost that
anything currently uses.

    python scripts/convert_v1_logs.py logs            # convert in place
    python scripts/convert_v1_logs.py logs --dry-run  # say what it would do
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4


FORMAT_VERSION = 2

# The eight metric names a version 1 file can contain, and the group each was
# nested under. Frozen here on purpose: this describes the old files, not
# whatever the metric registry happens to hold today.
VERSION_1_GROUPS = {
    "activation_metrics": (
        "layer_variance",
        "kurtosis",
        "top_energy_share",
        "participation_ratio",
    ),
    "attention_metrics": ("mean_entropy", "sink_mass", "sink_head_ratio"),
    "contribution_metrics": ("logit_shift_rms",),
}


def prefixed_name(model_id: str) -> str:
    """Give an old bare model id the prefix today's names carry."""
    if ":" in model_id:
        return model_id
    if model_id == "google/gemma-3-4b-it":
        return "custom:gemma-3-4b-it"
    return f"tl:{model_id}"


def new_run_id(when: str) -> str:
    """Same shape the app generates, but built from the record's own timestamp."""
    try:
        stamp = datetime.fromisoformat(when).strftime("%Y-%m-%d_%H-%M-%S")
    except ValueError:
        stamp = "unknown"
    return f"run_{stamp}_{uuid4().hex[:6]}"


def convert_record(record: dict) -> dict:
    model = record["model"]
    context = record.get("context") or {}
    name = prefixed_name(str(model["id"]))

    layers = []
    for entry in record["metrics"]["layer_analysis"]:
        metrics = {}
        for group, metric_names in VERSION_1_GROUPS.items():
            values = entry.get(group) or {}
            for metric_name in metric_names:
                value = values.get(metric_name)
                metrics[metric_name] = None if value is None else float(value)
        layers.append(
            {
                "layer": int(entry["layer_index"]),
                "metrics": metrics,
                "top_tokens": entry.get("top_tokens") or [],
            }
        )

    return {
        "format_version": FORMAT_VERSION,
        "run_id": new_run_id(str(record["timestamp"])),
        "timestamp": str(record["timestamp"]),
        # Every version 1 record was made by clicking Analyze in the browser.
        # That is a fact about these files, not a stand-in for an unknown value.
        "source": "gui",
        "batch_id": None,
        "model": {
            "name": name,
            "label": str(model["label"]),
            "source": name.split(":", 1)[0],
            "layer_count": model.get("layer_count"),
            "layer_width": model.get("layer_width"),
            "stage_names": model.get("stage_sequence") or [],
            "prompt_style": model.get("prompt_mode", "base"),
        },
        "prompt": {
            "text": str(record["request"]["prompt"]),
            "rendered": None,
            "tokens": context.get("tokens") or [],
            "prompt_token_mask": None,
            "target_position": context.get("target_position"),
            "target_token": context.get("target_token", ""),
            "target_token_id": context.get("target_token_id"),
        },
        "layers": layers,
        "activations_file": None,
    }


def convert_file(path: Path, dry_run: bool) -> tuple[int, int]:
    """Returns (converted, already current). Leaves the file alone on any error."""
    converted_lines = []
    converted = 0
    already = 0

    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        record = json.loads(raw)
        if int(record.get("format_version", 1)) >= FORMAT_VERSION:
            converted_lines.append(json.dumps(record, ensure_ascii=True))
            already += 1
            continue
        try:
            converted_lines.append(
                json.dumps(convert_record(record), ensure_ascii=True)
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
        converted += 1

    if converted and not dry_run:
        # Write beside the original first, so a failure halfway through cannot
        # leave a half-written log file behind.
        beside = path.with_suffix(".jsonl.converting")
        beside.write_text("\n".join(converted_lines) + "\n", encoding="utf-8")
        beside.replace(path)

    return converted, already


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="folder holding metrics_*.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="say what would change")
    args = parser.parse_args(argv)

    if not args.log_dir.is_dir():
        print(f"No such folder: {args.log_dir}", file=sys.stderr)
        return 2

    total_converted = 0
    total_already = 0
    for path in sorted(args.log_dir.glob("metrics_*.jsonl")):
        try:
            converted, already = convert_file(path, args.dry_run)
        except (ValueError, OSError) as exc:
            print(f"Left {path.name} alone: {exc}", file=sys.stderr)
            return 1
        total_converted += converted
        total_already += already
        if converted:
            action = "would convert" if args.dry_run else "converted"
            print(f"{path.name}: {action} {converted}, already current {already}")

    print(
        f"Done: {total_converted} record(s) "
        f"{'to convert' if args.dry_run else 'converted'}, "
        f"{total_already} already current."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
