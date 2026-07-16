from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.api.recognize import handle_recognize_request
from server.config import RecognitionBackendConfig


def _path_debug(path: Path | None) -> dict:
    if path is None:
        return {
            "configured": False,
            "path": "",
            "exists": False,
            "is_file": False,
        }
    return {
        "configured": True,
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
    }


def _read_label_count(path: Path | None) -> int | None:
    if path is None or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return 0
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
        return len(raw) if isinstance(raw, list) else None
    return len([line for line in text.splitlines() if line.strip()])


def build_debug_config() -> dict:
    config = RecognitionBackendConfig.from_env()
    model = _path_debug(config.model_path)
    labels = _path_debug(config.labels_path)
    label_count = None
    labels_error = ""
    try:
        label_count = _read_label_count(config.labels_path)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        labels_error = str(exc)

    return {
        "environment": {
            "HOLISTIC_RECOGNIZER_MODE": os.environ.get("HOLISTIC_RECOGNIZER_MODE", ""),
            "HOLISTIC_MODEL_PATH": os.environ.get("HOLISTIC_MODEL_PATH", ""),
            "HOLISTIC_LABELS_PATH": os.environ.get("HOLISTIC_LABELS_PATH", ""),
            "HOLISTIC_TOP_K": os.environ.get("HOLISTIC_TOP_K", ""),
        },
        "resolved": {
            "mode": config.mode,
            "top_k": config.top_k,
            "model": model,
            "labels": labels,
            "label_count": label_count,
            "labels_error": labels_error,
        },
        "api": {
            "recognize": "/api/recognize",
            "debug_config": "/api/debug/config",
        },
    }


class HolisticDevHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=str(REPO_ROOT if directory is None else directory), **kwargs)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_common_headers()
        self.end_headers()

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/api/debug/config":
            self._send_json(build_debug_config())
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/recognize":
            self.send_error(HTTPStatus.NOT_FOUND, "Unsupported API path.")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON payload."}, status=HTTPStatus.BAD_REQUEST)
            return

        result = handle_recognize_request(payload)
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

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve holistic-live static files with a stub /api/recognize endpoint."
    )
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the dev server on.")
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), HolisticDevHandler)
    print(f"Serving {REPO_ROOT} at http://127.0.0.1:{args.port}/")
    print("Stub recognizer endpoint: POST /api/recognize")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
