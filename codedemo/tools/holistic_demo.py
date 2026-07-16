from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_PATH = "/web/holistic-demo/"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.api.recognize import handle_recognize_request
from server.api.recognize_asl import handle_recognize_asl_request
from tools.holistic_live_dev_server import build_debug_config


class HolisticDemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str | None = None, **kwargs):
        root = REPO_ROOT if directory is None else Path(directory)
        super().__init__(*args, directory=str(root), **kwargs)

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/api/debug/config":
            self._send_json(build_debug_config())
            return
        if self.path in ("", "/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", DEMO_PATH)
            self.end_headers()
            return
        super().do_GET()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_common_headers()
        self.end_headers()

    def do_POST(self) -> None:
        import sys
        print(f"[DEBUG] POST {self.path}", flush=True, file=sys.stderr)
        path = urlsplit(self.path).path
        if path == "/api/recognize":
            handler = handle_recognize_request
        elif path == "/api/recognize-asl":
            handler = handle_recognize_asl_request
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Unsupported API path.")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(
                {"error": "Invalid JSON payload."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        try:
            result = handler(payload)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self._send_json(
                {"error": f"{type(exc).__name__}: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json(result.body, status=result.status)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        if path.endswith(".task"):
            return "application/octet-stream"
        guessed = mimetypes.guess_type(path)[0]
        return guessed or "application/octet-stream"

    def _send_common_headers(self) -> None:
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Origin", "*")

    def _send_json(
        self,
        payload: dict,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve the COMPUTEX TSL demo page and recognition API."
    )
    parser.add_argument("--port", type=int, default=8010, help="Port to bind.")
    args = parser.parse_args()

    from server.services.service_factory import create_inference_service
    from server.config import RecognitionBackendConfig
    cfg = RecognitionBackendConfig.from_env()
    print(f"[CONFIG] mode={cfg.mode}  model={cfg.model_path}  labels={cfg.labels_path}")
    try:
        svc = create_inference_service()
        print(f"[CONFIG] Service loaded: {type(svc).__name__}")
    except Exception as exc:
        print(f"[CONFIG] Service FAILED to load: {exc}")
        raise

    server = ThreadingHTTPServer(("127.0.0.1", args.port), HolisticDemoHandler)
    server.socket.settimeout(None)
    print(f"Serving COMPUTEX demo at http://127.0.0.1:{args.port}{DEMO_PATH}")
    print("Recognizer endpoint: POST /api/recognize")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
