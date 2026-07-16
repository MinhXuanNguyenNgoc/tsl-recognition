"""
Demo server for TSL recognition.

Tries Phase 1 model first (bigru_phase1.onnx, 45 words, 180-dim).
Falls back to Phase 0 model (gru_model.onnx, 4 classes, 372-dim).

Run: py -3.11 experiments/demo_server.py
Open: http://127.0.0.1:8020/web/demo-tsl/    ← Phase 1 button-trigger demo
      http://127.0.0.1:8020/web/holistic-live/ ← Phase 0 streaming demo

Override model via env vars:
    $env:HOLISTIC_MODEL_PATH  = "path\to\model.onnx"
    $env:HOLISTIC_LABELS_PATH = "path\to\labels.json"
    py -3.11 experiments/demo_server.py
"""
from __future__ import annotations

import json
import mimetypes
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
CODEDEMO_DIR = EXPERIMENTS_DIR.parent / "codedemo"

# Phase 1 model (180-dim, 45 words) — prefer v2 (proper split) over v1 (leaky)
PHASE1_MODEL = EXPERIMENTS_DIR / "bigru" / "artifacts" / "bigru_phase1_v2.onnx"
PHASE1_LABELS = EXPERIMENTS_DIR / "bigru" / "artifacts" / "labels_phase1.json"
_PHASE1_FALLBACK = EXPERIMENTS_DIR / "bigru" / "artifacts" / "bigru_phase1.onnx"

# Phase 0 model (372-dim, 4 sentences) — fallback
PHASE0_MODEL = EXPERIMENTS_DIR / "gru" / "artifacts" / "gru_model.onnx"
PHASE0_LABELS = CODEDEMO_DIR / "training" / "artifacts" / "labels.txt"

def _resolve_model_paths() -> tuple[Path, Path]:
    model_env = os.environ.get("HOLISTIC_MODEL_PATH")
    labels_env = os.environ.get("HOLISTIC_LABELS_PATH")
    if model_env and labels_env:
        return Path(model_env), Path(labels_env)
    if PHASE1_MODEL.exists() and PHASE1_LABELS.exists():
        return PHASE1_MODEL, PHASE1_LABELS
    if _PHASE1_FALLBACK.exists() and PHASE1_LABELS.exists():
        return _PHASE1_FALLBACK, PHASE1_LABELS
    return PHASE0_MODEL, PHASE0_LABELS

_MODEL_PATH, _LABELS_PATH = _resolve_model_paths()

os.environ.setdefault("HOLISTIC_RECOGNIZER_MODE", "auto")
os.environ["HOLISTIC_MODEL_PATH"] = str(_MODEL_PATH)
os.environ["HOLISTIC_LABELS_PATH"] = str(_LABELS_PATH)
os.environ["HOLISTIC_TOP_K"] = "1"

sys.path.insert(0, str(CODEDEMO_DIR))

from server.api.recognize import handle_recognize_request  # noqa: E402
from server.services.service_factory import create_inference_service  # noqa: E402

# Load model once at startup — shared across all requests.
_inference_service = None


def get_inference_service():
    global _inference_service
    if _inference_service is None:
        _inference_service = create_inference_service()
    return _inference_service


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url_path = self.path.split("?")[0].split("#")[0]
        if url_path in ("", "/"):
            self.send_response(HTTPStatus.FOUND)
            # Default to Phase 1 demo if model is loaded, else holistic-live
            target = "/web/demo-tsl/" if _MODEL_PATH == PHASE1_MODEL else "/web/holistic-live/"
            self.send_header("Location", target)
            self.end_headers()
            return

        file_path = CODEDEMO_DIR / url_path.lstrip("/")
        if file_path.is_dir():
            file_path = file_path / "index.html"
        if file_path.is_file():
            data = file_path.read_bytes()
            mime = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            if str(file_path).endswith(".task"):
                mime = "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self._cors_headers()
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, f"Not found: {url_path}")

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)

        try:
            payload = json.loads(body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"Bad JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            result = handle_recognize_request(payload, service=get_inference_service())
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        body_dict = dict(result.body)
        if body_dict.get("confidence", 1.0) < 0.5:
            body_dict["text"] = "Not recognized"
            body_dict["draft_text"] = ""
        self._send_json(body_dict, result.status)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors_headers()
        self.end_headers()

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        print(f"  {self.command} {self.path} -> {fmt % args}", flush=True)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8020

    print(f"Model : {_MODEL_PATH}", flush=True)
    print(f"Labels: {_LABELS_PATH}", flush=True)
    print("Loading model…", flush=True)

    svc = get_inference_service()
    print(f"  Format : {svc._model_format}", flush=True)
    print(f"  Labels : {svc._labels[:5]} ... ({len(svc._labels)} total)", flush=True)
    print(f"  top_k  : {svc._top_k}", flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    demo_url = "/web/demo-tsl/" if _MODEL_PATH == PHASE1_MODEL else "/web/holistic-live/"
    print(f"\nDemo: http://127.0.0.1:{port}{demo_url}", flush=True)
    print("Press Ctrl+C to stop.\n", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
