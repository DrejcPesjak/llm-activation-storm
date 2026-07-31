from __future__ import annotations

import base64
import sys
from pathlib import Path

import torch

from .. import running
from ..comparing import CompareStore
from ..metrics import (
    GROUP_LABELS,
    compute_metrics,
    list_metrics,
    needs_attention,
    needs_logits,
)
from ..saving import save_run
from ..types import FlowStep


STAGE_LABELS = {
    "embeddings": "EMB",
    "attn_out": "ATTN",
    "resid_after_attn": "RESID",
    "mlp_out": "MLP",
    "resid_after_mlp": "RESID",
}


def signed_scale(values: torch.Tensor, quantile: float = 0.995) -> float:
    flat = values.abs().reshape(-1)
    if flat.numel() == 0:
        return 1.0
    scale = float(torch.quantile(flat, quantile).item())
    return scale if scale > 1e-6 else 1.0


def encode_signed_field(values: torch.Tensor, scale: float) -> str:
    normalized = torch.clamp(values / scale, -1.0, 1.0)
    quantized = torch.round((normalized + 1.0) * 127.5).to(torch.uint8)
    return base64.b64encode(quantized.numpy().tobytes()).decode("ascii")


def build_flow_steps(activations) -> list[FlowStep]:
    """Turn captured stages into the small pictures the run page draws."""
    steps: list[FlowStep] = []
    layer_numbers = [-1, *activations.layer_numbers()]
    for layer in layer_numbers:
        captured = activations.stages_for(layer)
        for stage_id in activations.model.stage_sequence:
            if stage_id not in captured:
                continue
            field = activations.selected(captured[stage_id])
            scale = signed_scale(field)
            steps.append(
                FlowStep(
                    step_index=len(steps),
                    layer=layer,
                    stage=stage_id,
                    stage_label=STAGE_LABELS[stage_id],
                    rows=int(field.shape[0]),
                    cols=int(field.shape[1]),
                    scale=round(scale, 6),
                    pixels=encode_signed_field(field, scale),
                )
            )
    return steps


def metric_catalog(metric_names: tuple[str, ...] | None = None) -> list[dict]:
    """Everything the run page needs to display every registered metric."""
    requested = set(metric_names) if metric_names is not None else None
    known_names = set()
    catalog = []
    for group, label in GROUP_LABELS.items():
        metrics = [
            {
                "name": info.name,
                "label": info.label,
                "unit": info.unit,
                "decimals": info.decimals,
                "description": info.description,
            }
            for info in list_metrics()
            if info.group == group
            and (requested is None or info.name in requested)
        ]
        known_names.update(metric["name"] for metric in metrics)
        if metrics or requested is None:
            catalog.append({"group": group, "label": label, "metrics": metrics})
    if requested is not None:
        unknown = [
            {
                "name": name,
                "label": name.replace("_", " ").title(),
                "unit": "",
                "decimals": 2,
                "description": "Saved metric not registered in this process.",
            }
            for name in metric_names
            if name not in known_names
        ]
        if unknown:
            catalog.append(
                {"group": "other", "label": "Other Metrics", "metrics": unknown}
            )
    return catalog


class ActivationStormApp:
    def __init__(
        self,
        static_dir: Path,
        save_runs: bool = False,
        log_dir: Path | None = None,
    ) -> None:
        self.static_dir = static_dir
        self.save_runs = save_runs
        self.log_dir = log_dir or Path("logs")

    def models_payload(self) -> dict:
        current = running.current_model()
        return {
            "models": [model.to_dict() for model in running.list_models()],
            "loaded": current.id if current is not None else None,
            "logging_enabled": self.save_runs,
            # Model files that were found but could not be used. The page says so,
            # because a broken file is otherwise invisible unless you happen to be
            # watching the terminal.
            "skipped": [
                {"name": name, "error": error}
                for name, error in running.skipped_models()
            ],
        }

    def load_model_payload(self, payload: dict) -> dict:
        name = payload.get("name")
        if not name:
            raise ValueError("name is required.")
        model = running.load_model(name)
        return {"status": "ready", "model": model.to_dict()}

    def unload_model_payload(self) -> dict:
        running.unload_model()
        return {"status": "empty"}

    def analyze(self, payload: dict) -> dict:
        """Run once, then make every number and picture the page needs."""
        prompt = payload.get("prompt", "")
        save_requested = self.save_runs and bool(payload.get("save", False))
        save_activations = save_requested and bool(
            payload.get("save_activations", False)
        )
        with running.prompt_session(
            prompt,
            include_attention=needs_attention() or save_activations,
            include_logits=needs_logits(),
        ) as activations:
            run_metrics = compute_metrics(activations)
            steps = build_flow_steps(activations)
            saved_to = self._save_run(
                run_metrics,
                activations=activations if save_activations else None,
                save_attention=save_activations,
                requested=save_requested,
            )
            return {
                "model": activations.model.to_dict(),
                "tokens": list(activations.tokens),
                "prompt_token_mask": list(activations.prompt_token_mask),
                "target_position": activations.target_position,
                "target_token": activations.target_token,
                "steps": [step.to_dict() for step in steps],
                "layers": [layer.to_dict() for layer in run_metrics.layers],
                "metric_catalog": metric_catalog(),
                "saved_to": saved_to,
            }

    def architecture_payload(self) -> dict:
        model = running.current_model()
        if model is None:
            raise ValueError("No model is loaded. Load a model first.")
        return {
            "model": model.to_dict(),
            "architecture": running.model_architecture(),
        }

    def runs_payload(self, directory: str | None = None) -> dict:
        folder = self._log_folder(directory)
        return {
            "dir": str(folder),
            "runs": [
                summary.to_dict()
                for summary in CompareStore(folder).list_runs()
            ],
        }

    def compare_payload(self, payload: dict) -> dict:
        folder = self._log_folder(payload.get("dir"))
        comparison = CompareStore(folder).compare(payload)
        result = comparison.to_dict()
        result["metric_catalog"] = metric_catalog(comparison.metric_names)
        return result

    def _log_folder(self, directory) -> Path:
        if directory is None or not str(directory).strip():
            folder = self.log_dir
        else:
            folder = Path(str(directory)).expanduser()
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"Log path is not a directory: {folder}")
        return folder

    def _save_run(
        self,
        run_metrics,
        *,
        activations=None,
        save_attention: bool = False,
        requested: bool = False,
    ) -> str | None:
        """Saving must never take an answer away from the browser."""
        if not self.save_runs or not requested:
            return None
        try:
            path = save_run(
                run_metrics,
                log_dir=self.log_dir,
                source="gui",
                activations=activations,
                save_attention=save_attention,
            )
            return str(path)
        except Exception:
            print("Saving the run failed.", file=sys.stderr)
            return None
