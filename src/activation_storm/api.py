from __future__ import annotations

import base64
import json
import mimetypes
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

from .cross_inspect import CrossInspectStore
from . import running
from .metrics import (
    GROUP_LABELS,
    compute_metrics,
    list_metrics,
    needs_attention,
    needs_logits,
)
from .saving import save_run
from .types import FlowStep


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


def metric_catalog() -> list[dict]:
    """Everything the run page needs to display every registered metric."""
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
        ]
        catalog.append({"group": group, "label": label, "metrics": metrics})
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
        self.cross_inspect_store = CrossInspectStore(self.log_dir)

    def models_payload(self) -> dict:
        current = running.current_model()
        return {
            "models": [model.to_dict() for model in running.list_models()],
            "loaded": current.id if current is not None else None,
            "logging_enabled": self.save_runs,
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
        activations = running.run_prompt(
            prompt,
            include_attention=needs_attention() or save_activations,
            include_logits=needs_logits(),
        )
        try:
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
        finally:
            activations.release()

    def architecture_payload(self) -> dict:
        model = running.current_model()
        if model is None:
            raise ValueError("No model is loaded. Load a model first.")
        return {
            "model": model.to_dict(),
            "architecture": running.model_architecture(),
        }

    def cross_inspect_runs_payload(self) -> dict:
        return {
            "runs": [summary.to_dict() for summary in self.cross_inspect_store.list_runs()],
        }

    def cross_inspect_analyze_payload(self, payload: dict) -> dict:
        return self.cross_inspect_store.analyze(payload)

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


class ActivationStormHandler(BaseHTTPRequestHandler):
    server_version = "ActivationStorm/0.1"

    @property
    def app(self) -> ActivationStormApp:
        return self.server.app

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if path == "/api/models":
            self._send_json(HTTPStatus.OK, self.app.models_payload())
            return
        if path == "/api/cross-inspect/runs":
            self._send_json(HTTPStatus.OK, self.app.cross_inspect_runs_payload())
            return
        if path == "/api/architecture":
            try:
                self._send_json(HTTPStatus.OK, self.app.architecture_payload())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                traceback.print_exc()
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        if path in {"/cross-inspect", "/cross-inspect/"}:
            self._serve_static("/cross_inspect.html")
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in {
            "/api/analyze",
            "/api/model/load",
            "/api/model/unload",
            "/api/cross-inspect/analyze",
        }:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw or b"{}")
            if path == "/api/analyze":
                result = self.app.analyze(payload)
            elif path == "/api/model/load":
                result = self.app.load_model_payload(payload)
            elif path == "/api/model/unload":
                result = self.app.unload_model_payload()
            elif path == "/api/cross-inspect/analyze":
                result = self.app.cross_inspect_analyze_payload(payload)
            self._send_json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _serve_static(self, path: str) -> None:
        requested = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (self.app.static_dir / requested).resolve()
        if not str(target).startswith(str(self.app.static_dir.resolve())) or not target.exists():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):  # noqa: A003
        return

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ActivationStormServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_cls, app: ActivationStormApp):
        super().__init__(server_address, handler_cls)
        self.app = app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    log_dir: str | Path = "logs",
    enable_logging: bool = True,
) -> None:
    static_dir = Path(__file__).with_name("static")
    log_dir_path = Path(log_dir)
    app = ActivationStormApp(
        static_dir=static_dir, save_runs=enable_logging, log_dir=log_dir_path
    )
    server = ActivationStormServer((host, port), ActivationStormHandler, app)
    print(f"Activation Storm running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
