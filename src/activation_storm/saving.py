"""Writing and reading log files.

This file is the seam between making runs and looking at them. Everything above
it needs a model and a GPU; everything below it needs neither, which is why
nothing expensive is imported at the top. numpy is imported inside the one
function that writes raw activations, so reading log files works on a machine
with nothing installed.

One flat folder, one JSON object per line, one line per prompt. Grouping comes
from fields inside the records -- `source` and `batch_id` -- never from folder
names, because files get copied off clusters and merged and the grouping has to
survive that.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .types import LayerNumbers, RunMetrics, TopToken


FORMAT_VERSION = 2

# Where a run came from. The compare page filters by this.
SOURCES = ("gui", "batch", "library")

# A batch name ends up in a file name, so it may not contain a path separator or
# a dot-dot. Spelling out what is allowed is safer than listing what is not.
BATCH_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

# All normal runs in one process append to one file, as they do today.
_SESSION_STAMP = datetime.now().strftime("%Y-%m-%d_%H-%M")

# Two browser requests can be served at once, so appending is serialised.
_WRITE_LOCK = threading.Lock()


def save_run(
    metrics: RunMetrics,
    *,
    log_dir: str | Path = "logs",
    activations=None,
    save_attention: bool = False,
    source: str = "library",
    batch_id: str | None = None,
) -> Path:
    """Write one measured run to a log file. Returns the file it was written to.

    Pass `activations` as well to also write the raw tensors next to it. That is
    never the default: a 3B model on a 20-token prompt is about 13 MB, and a
    500-prompt batch is tens of gigabytes.
    """
    _check_source(source)
    if batch_id is not None:
        validate_batch_id(batch_id)

    folder = Path(log_dir)
    run_id = _new_run_id()
    path = _log_file(folder, batch_id)

    record = _build_record(
        metrics,
        run_id=run_id,
        source=source,
        batch_id=batch_id,
        activations_file=None,
    )

    activations_path: Path | None = None
    try:
        if activations is not None:
            # Write the tensors first, so a log line never points at a file that
            # is not there.
            relative = _activations_path(run_id, batch_id)
            activations_path = folder / relative
            _write_activations(
                activations,
                activations_path,
                save_attention=save_attention,
            )
            record["activations_file"] = str(relative)

        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=True)
        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.write("\n")
    except Exception:
        # A raw tensor file without its log record is unreachable from the app
        # and can be very large. Best-effort cleanup preserves the original
        # saving error.
        if activations_path is not None:
            try:
                activations_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return path


def _check_source(source: str) -> None:
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {source!r}.")


def validate_batch_id(batch_id: str) -> None:
    """Check a batch name before a slow model load starts."""
    if not BATCH_NAME.fullmatch(batch_id):
        raise ValueError(
            f"Batch name {batch_id!r} must be 1 to 64 letters, digits, dots, "
            f"dashes or underscores, starting with a letter or digit. It becomes "
            f"part of a file name."
        )


def _new_run_id() -> str:
    """Readable when grepping a log, and unique across processes and machines."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"run_{stamp}_{uuid4().hex[:6]}"


def _log_file(folder: Path, batch_id: str | None) -> Path:
    """One file per server session, or one file holding only one batch."""
    if batch_id is None:
        name = f"metrics_{_SESSION_STAMP}.jsonl"
    else:
        name = f"metrics_{datetime.now():%Y-%m-%d}_{batch_id}.jsonl"

    path = folder / name
    if path.parent.resolve() != folder.resolve():
        raise ValueError(f"Refusing to write outside the log folder: {path}")
    return path


def _activations_path(run_id: str, batch_id: str | None) -> Path:
    """Named after the run, so the log line and the tensor file obviously match.

    The design notes suggested a counter here. A counter needs state shared
    between processes, so two batch workers writing into one folder would
    silently overwrite each other's tens of megabytes.
    """
    stem = run_id if batch_id is None else f"{batch_id}_{run_id}"
    return Path("activations") / f"{stem}.npz"


def _build_record(
    metrics: RunMetrics,
    *,
    run_id: str,
    source: str,
    batch_id: str | None,
    activations_file: str | None,
) -> dict:
    model = metrics.model
    return {
        "format_version": FORMAT_VERSION,
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "batch_id": batch_id,
        "model": {
            "name": model.id,
            "label": model.label,
            "source": model.id.split(":", 1)[0] if ":" in model.id else "",
            "layer_count": model.layer_count,
            "layer_width": model.layer_width,
            "stage_names": list(model.stage_sequence),
            "prompt_style": model.prompt_mode,
        },
        "prompt": {
            "text": metrics.prompt,
            "rendered": metrics.rendered_prompt,
            "tokens": list(metrics.tokens),
            "prompt_token_mask": list(metrics.prompt_token_mask),
            "target_position": metrics.target_position,
            "target_token": metrics.target_token,
            "target_token_id": metrics.target_token_id,
        },
        "layers": [layer.to_dict() for layer in metrics.layers],
        "activations_file": activations_file,
    }


def _write_activations(activations, path: Path, *, save_attention: bool) -> None:
    """Write one run's raw tensors as a single `.npz`.

    Everything is cast to float16, which halves the file for no loss that
    matters when the numbers are being looked at rather than trained on. Not
    compressed: these files are big and writing speed matters more than size.
    """
    import numpy  # local, so reading log files needs nothing installed

    arrays = {}
    for stage, tensor in activations.stages_for(-1).items():
        arrays[stage] = _as_float16(tensor)

    for layer in activations.layer_numbers():
        for stage, tensor in activations.stages_for(layer).items():
            arrays[f"L{layer:02d}.{stage}"] = _as_float16(tensor)
        if save_attention:
            attention = activations.attention(layer)
            if attention is not None:
                arrays[f"L{layer:02d}.attention"] = _as_float16(attention)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        numpy.savez(handle, **arrays)


def _as_float16(tensor):
    """Works on a torch tensor without this file knowing what torch is.

    The cast to half happens while the values are still a tensor, and before
    they are moved off the GPU. Both parts matter: models run in bfloat16, which
    numpy cannot represent at all, and halving first means half as much to copy
    across.
    """
    import numpy

    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    if hasattr(tensor, "half"):
        tensor = tensor.half()
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    if hasattr(tensor, "numpy"):
        tensor = tensor.numpy()
    return numpy.asarray(tensor).astype(numpy.float16, copy=False)


# ---------------------------------------------------------------- reading ----


@dataclass(frozen=True)
class SavedRun:
    """One line read back from a log file. No tensors, no torch, no model."""

    run_id: str
    log_file: str
    timestamp: str
    source: str
    batch_id: str | None
    model_name: str
    model_label: str
    prompt_style: str
    layer_count: int
    prompt: str
    target_token: str
    layers: list[LayerNumbers]
    activations_file: str | None


# The eight metric names a version 1 file can contain, and the group each one
# was nested under. Written down here rather than read from the metric registry
# on purpose: an old file holds exactly these, while the registry holds whatever
# is registered today and will drift away from it.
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


def legacy_name(model_id: str) -> str:
    """Map a model id written by an older version onto today's prefixed name.

    Log files written before model names got a `tl:` / `custom:` prefix store the
    bare id, e.g. `gpt2-small` or `google/gemma-3-4b-it`. Without this the same
    model would look like two different ones, and old runs could not be compared
    against new ones.
    """
    if ":" in model_id:
        return model_id
    if model_id == "google/gemma-3-4b-it":
        return "custom:gemma-3-4b-it"
    return f"tl:{model_id}"


def read_runs(log_dir: str | Path) -> list[SavedRun]:
    """Every run in one flat folder, oldest file first.

    Reads `metrics_*.jsonl` only, and does not look in subfolders. A line that
    cannot be understood is skipped rather than taking the whole folder down --
    a half-written last line is normal if the app was interrupted.
    """
    folder = Path(log_dir)
    runs: list[SavedRun] = []
    if not folder.exists():
        return runs

    for path in sorted(folder.glob("metrics_*.jsonl")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line_number, raw_line in enumerate(lines, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
                if int(record.get("format_version", 1)) >= 2:
                    runs.append(_read_version_2(record, path))
                else:
                    runs.append(_read_version_1(record, path, line_number))
            except (ValueError, TypeError, KeyError, LookupError, AttributeError):
                continue

    return runs


def _read_version_2(record: dict, path: Path) -> SavedRun:
    model = record["model"]
    prompt = record["prompt"]
    return SavedRun(
        run_id=str(record["run_id"]),
        log_file=path.name,
        timestamp=str(record["timestamp"]),
        source=str(record.get("source", "library")),
        batch_id=record.get("batch_id"),
        model_name=str(model["name"]),
        model_label=str(model["label"]),
        prompt_style=str(model.get("prompt_style", "base")),
        layer_count=int(model.get("layer_count") or len(record["layers"])),
        prompt=str(prompt["text"]),
        target_token=str(prompt.get("target_token", "")),
        layers=[
            LayerNumbers(
                layer=int(entry["layer"]),
                metrics={
                    name: _as_float(value)
                    for name, value in (entry.get("metrics") or {}).items()
                },
                top_tokens=_read_top_tokens(entry.get("top_tokens")),
            )
            for entry in record["layers"]
        ],
        activations_file=record.get("activations_file"),
    )


def _read_version_1(record: dict, path: Path, line_number: int) -> SavedRun:
    """The shape written before the format had a version number.

    Metrics were nested in three groups; they come back flat, so nothing above
    this function has to know two shapes.
    """
    model = record["model"]
    layer_analysis = record["metrics"]["layer_analysis"]
    if not isinstance(layer_analysis, list) or not layer_analysis:
        raise ValueError("No layers in this record.")

    layers = []
    for entry in layer_analysis:
        metrics = {}
        for group, names in VERSION_1_GROUPS.items():
            values = entry.get(group) or {}
            for name in names:
                metrics[name] = _as_float(values.get(name))
        layers.append(
            LayerNumbers(
                layer=int(entry["layer_index"]),
                metrics=metrics,
                top_tokens=_read_top_tokens(entry.get("top_tokens")),
            )
        )

    return SavedRun(
        # Old files have no run id, so the file and line number is the identity.
        run_id=f"{path.name}:{line_number}",
        log_file=path.name,
        timestamp=str(record["timestamp"]),
        # Every version 1 record was made by clicking Analyze in the browser.
        # That is a fact about these files, not a stand-in for an unknown value.
        source="gui",
        batch_id=None,
        model_name=legacy_name(str(model["id"])),
        model_label=str(model["label"]),
        prompt_style=str(model.get("prompt_mode", "base")),
        layer_count=int(model.get("layer_count") or len(layer_analysis)),
        prompt=str(record["request"]["prompt"]),
        target_token=str((record.get("context") or {}).get("target_token", "")),
        layers=layers,
        activations_file=None,
    )


def _read_top_tokens(raw) -> list[TopToken]:
    if not raw:
        return []
    return [
        TopToken(
            token_id=int(token["token_id"]),
            token=str(token["token"]),
            logit=float(token["logit"]),
        )
        for token in raw
    ]


def _as_float(value) -> float:
    """A metric a record does not have reads as not-a-number, never as zero."""
    if value is None:
        return float("nan")
    return float(value)
