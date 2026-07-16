# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

This is a fork of Google's MediaPipe framework targeting a COMPUTEX 2026 demonstration. The `mitac` branch adds:
- A browser-based real-time holistic inference app (`web/holistic-live/`)
- A Python desktop holistic MVP (`mediapipe/examples/python/holistic_mvp/`)
- Windows packaging and serving tools (`tools/`)

## Build System

**Primary build tool: Bazel** (minimum 3.7.2). The WORKSPACE file manages dependencies; MODULE.bazel exists but is just a migration stub.

```bash
# Standard optimized build
bazel build -c opt //mediapipe/...

# CPU-only (no GPU)
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 //mediapipe/...

# Windows platform config
bazel build --config=windows //mediapipe/...
```

## Running Tests

```bash
# All Bazel tests
bazel test //mediapipe/...

# Single Bazel test target
bazel test //mediapipe/python:calculator_graph_test

# Python MVP unit tests (no Bazel needed)
python -m pytest tests/holistic_mvp/
```

## Running the Web App (Dev)

Serve from repo root so the app can reach the model at `../../mediapipe/models/`:

```bash
py -3.11 -m http.server 8000
# Open: http://localhost:8000/web/holistic-live/
```

## Running the Python Desktop MVP

```bash
python -m mediapipe.examples.python.holistic_mvp.main camera
python -m mediapipe.examples.python.holistic_mvp.main image --input path/to/image.jpg
python -m mediapipe.examples.python.holistic_mvp.main video --input path/to/video.mp4
```

## Windows Tooling

| Script | Purpose |
|--------|---------|
| `tools/package_holistic_web.ps1` | Bundles web app + model + server into `dist\holistic-live-package\`. Use `-Zip` flag for a zip archive. |
| `tools/serve_static_site.ps1` | Pure-PowerShell static HTTP server with correct MIME types (including `.task` for ML models). Used by the packaged app. |
| `tools/holistic_mvp_image.py` | Standalone Windows CLI for single-image inference using the prebuilt MediaPipe wheel (no Bazel build required). |

## Architecture

### MediaPipe Core (`mediapipe/`)
- **`framework/`** — Graph execution engine; `CalculatorGraph` runs pipelines of `Calculator` nodes connected by `Packet` streams.
- **`calculators/`** — Reusable processing nodes (image, video, tflite, etc.).
- **`graphs/`** — Pre-built `.pbtxt` pipeline definitions.
- **`tasks/`** — Modern high-level API layered on top of the graph engine.
  - `tasks/python/vision/holistic_landmarker.py` — Python entry point for holistic detection.
  - `tasks/web/` — TypeScript/Wasm implementations for browser use.
  - `tasks/cc/` — C++ task implementations.
- **`modules/`** — Self-contained feature modules (face detection, hand, pose, etc.).
- **`models/`** — Bundled `.task` model files; `holistic_landmarker.task` (≈14 MB) is the key asset.

### Web App (`web/holistic-live/`)
Single-page static app; no build step required for development.

| File | Role |
|------|------|
| `app.js` | Orchestrates camera, inference, and rendering |
| `camera.js` | Webcam capture |
| `inference.js` | Wraps `HolisticLandmarker` from `@mediapipe/tasks-vision` |
| `renderer.js` | Canvas landmark drawing |
| `config.js` | Model path constant |

Known gaps: face mesh uses point-only rendering (no connector lines), segmentation not implemented.

### Python Desktop MVP (`mediapipe/examples/python/holistic_mvp/`)
Entry point: `main.py`. Runs holistic inference in image, video, or live-camera mode with Matplotlib/OpenCV preview.

Tests live in `tests/holistic_mvp/` and cover config presets, data schemas, and smoke inference.

## Key Configuration Files

- `.bazelrc` — Build flags, platform configs (`--config=windows`, `--config=android_arm64`, etc.), jobs, C++20 standard.
- `WORKSPACE` — All external Bazel dependencies.
- `requirements.txt` — Python deps (`absl-py`, `opencv-contrib-python`, `numpy`, `sounddevice`, `flatbuffers`).
- `package.json` — JS toolchain (TypeScript 5.3.3, Rollup, Bazel JS rules, protobufjs).
