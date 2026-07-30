from __future__ import annotations

import ipaddress
import json
import math
import mimetypes
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .routes import ActivationStormApp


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
        if path == "/api/runs":
            try:
                directory = parse_qs(parsed.query).get("dir", [None])[0]
                self._send_json(
                    HTTPStatus.OK,
                    self.app.runs_payload(directory),
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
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
            self._redirect("/compare")
            return
        if path in {"/compare", "/compare/"}:
            self._serve_static("/compare.html")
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
            "/api/compare",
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
            else:
                result = self.app.compare_payload(payload)
            self._send_json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _serve_static(self, path: str) -> None:
        target = static_target(self.app.static_dir, path)
        if target is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.PERMANENT_REDIRECT)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format, *args):  # noqa: A003
        return

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(_json_safe(payload), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _json_safe(value):
    """Turn unavailable metric values into JSON null at the HTTP boundary."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def static_target(static_dir: Path, path: str) -> Path | None:
    """Resolve one page path without allowing a sibling-prefix escape."""
    requested = "index.html" if path in ("", "/") else path.lstrip("/")
    root = static_dir.resolve()
    target = (root / requested).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        return None
    return target


class ActivationStormServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_cls, app: ActivationStormApp):
        super().__init__(server_address, handler_cls)
        self.app = app


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    log_dir: str | Path = "logs",
    enable_logging: bool = True,
) -> None:
    if not _is_loopback(host):
        print(
            "WARNING: Activation Storm is binding to a non-loopback address. "
            "Only do this on a network you trust."
        )

    pages_dir = Path(__file__).with_name("pages")
    app = ActivationStormApp(
        static_dir=pages_dir,
        save_runs=enable_logging,
        log_dir=Path(log_dir),
    )
    server = ActivationStormServer((host, port), ActivationStormHandler, app)
    print(f"Activation Storm running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
