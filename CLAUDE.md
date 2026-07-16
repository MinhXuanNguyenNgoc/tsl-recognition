# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Layout

| Folder | Purpose |
|--------|---------|
| `reportCurrentASLModel/` | LaTeX research report on ASL/TSL model survey (`main.pdf` is the compiled output) |
| `codedemo/` | Working demo app — a MediaPipe fork adapted for Taiwan Sign Language (TSL) recognition |
| `plans/` | Milestone plan documents — one file per milestone |

The detailed guidance for working inside `codedemo/` is in `codedemo/CLAUDE.md`.

---

## Planning Convention

**This file (`CLAUDE.md`) is the overall project goal and context document.** It does not track detailed task steps.

Milestone plans live in `plans/` as individual markdown files:
- `plans/M0-candidate-survey.md`
- `plans/M1-experiment-infrastructure.md`
- `plans/M2-gru-candidates.md`
- … and so on

Each milestone file describes: goal, deliverables, steps, acceptance criteria, and status. When starting work on a milestone, read its plan file first. When a milestone is complete, mark it done in its plan file.

Subplans (detailed task breakdowns within a milestone) are added to the same milestone file or as `plans/M2-gru-candidates-subplan.md` when depth warrants it. Subplans are created only after the milestone plan is reviewed and approved.

---

## Project Nature — Read This First

**This is an active research project, not a production system.**

The question being investigated is: *can an existing sign language recognition pipeline be adapted to TSL and become a real product?* That question is not yet answered. Nothing has been validated on real TSL users at scale.

- `codedemo/` demonstrates the pipeline idea (Computex showcase). It is a concept demo, not a validated product.
- `experiments/` is where the actual research happens — training models, measuring accuracy, discovering limitations.
- Results so far show the approach is promising but the cross-signer gap (model trained on corpus signers vs. arbitrary users) is the critical unknown.
- Every major direction decision should be treated as a hypothesis to test, not an assumption.

---

## Project Background

The goal is to investigate the feasibility of building a Taiwan Sign Language (TSL) recognition system by reusing existing sign language recognition pipelines and adapting them to TSL with minimal development effort — **not** building a complete recognizer from scratch.

The `reportCurrentASLModel/` folder contains a research report covering:
- State-of-the-art ASL recognition models (architectures, datasets, performance)
- Linguistic differences and similarities between ASL and TSL
- Reusable components from existing ASL systems
- Transfer learning and domain adaptation approaches for ASL→TSL

The `codedemo/` folder is the demo pipeline built for a Computex showcase, based on [github.com/209sontung/sign-language](https://github.com/209sontung/sign-language). It serves as the baseline for the TSL PoC.

## Current Goal (Short-Term)

Validate that an existing sign language recognition pipeline can be adapted to TSL and perform real-time recognition on a small vocabulary. The PoC must:

- Use real-time webcam input
- Recognize approximately 3–5 TSL signs/phrases
- Display predictions in real time
- Demonstrate technical feasibility
- Identify major limitations and bottlenecks

## Recommended Pipeline Direction

Prioritize reusing existing components and applying transfer learning rather than building new models. Primary candidates (in order of preference):

1. **GRU-based models** — strong performance, low computational cost, currently implemented in `training/train/train_tsl_classifier.py`
2. **SignBERT** — transformer-based approach for future evaluation
3. **SPOTER** — pose-based transformer, for future evaluation

Run multiple approaches, compare on accuracy, implementation complexity, compute cost, and TSL transfer suitability. Do not commit to a single architecture upfront.

## Development Phases

Each phase is an independent task with its own implementation, testing, evaluation, and documentation. **Do not implement multiple phases in a single iteration.**

| Phase | Goal | Expected Output |
|-------|------|----------------|
| 1 — Reproduce Pipeline | Understand and reproduce the existing pipeline | Working MediaPipe Holistic, real-time landmark visualization |
| 2 — Build TSL Dataset | Collect a small TSL dataset | 3–5 signs, ~20–30 samples each, organized + annotated |
| 3 — Train Model | Train and validate a lightweight recognizer | GRU model, training/eval pipeline, preliminary accuracy |
| 4 — Real-Time Demo | Integrate trained model into live app | Webcam-based recognition, real-time display, bottleneck analysis |

**Current status:** Phase 1 and 2 infrastructure complete. Phase 3 (trained artifact) is the active blocker — see `codedemo/STATUS.md`.

## Project Goal

Build a real-time Taiwan Sign Language (TSL) recognition PoC that:
- Uses webcam + MediaPipe Holistic landmarks extracted in the browser
- Sends extracted feature windows to a Python backend for classification
- Outputs Traditional Chinese text via a gloss→text layer
- Recognizes a closed-set vocabulary of ~3–5 TSL phrases

The active implementation lives in `codedemo/` (branch `rectangle`).

---

## Developing in `codedemo/`

All commands below run from the `codedemo/` directory unless stated otherwise.

### Dev server (primary entry point)

```powershell
py -3.11 .\tools\holistic_live_dev_server.py
# Opens: http://localhost:8000/web/holistic-live/
```

Serves the static frontend and proxies `/recognize` to the backend recognition service.

### Plain HTTP server (no recognition backend)

```powershell
py -3.11 -m http.server 8000
# Open: http://localhost:8000/web/holistic-live/
```

### Python desktop holistic MVP

```powershell
python -m mediapipe.examples.python.holistic_mvp.main camera
python -m mediapipe.examples.python.holistic_mvp.main image --input path/to/image.jpg
python -m mediapipe.examples.python.holistic_mvp.main video --input path/to/video.mp4
```

### Tests

```powershell
py -3.11 -m pytest tests/server/
py -3.11 -m pytest tests/training/
py -3.11 -m pytest tests/holistic_mvp/
py -3.11 -m pytest tests/server/test_recognize_api.py   # single file
```

Always use `py -3.11 -m <module>` — do not invoke scripts by direct file path.

### Full ML workflow (after collecting and labeling captures)

```powershell
py -3.11 -m training.preprocess.build_feature_dataset
py -3.11 -m training.train.train_tsl_classifier
py -3.11 -m training.eval.evaluate_tsl_classifier
py -3.11 -m training.export.export_onnx
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.json --labels path\to\labels.txt
```

### Bazel (C++ / Android / full MediaPipe — rarely needed for TSL work)

```bash
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 //mediapipe/...
bazel test //mediapipe/python:calculator_graph_test
```

---

## Architecture

### End-to-end pipeline

```
Browser (web/holistic-live/)
  camera.js            -> webcam capture at 24-30 FPS
  inference.js         -> MediaPipe HolisticLandmarker (WASM)
  landmarks.js         -> structured frame construction
  smoothing.js         -> EMA + short carry-forward
  normalization.js     -> signer-relative coordinate normalization
  ring_buffer.js       -> rolling buffers (256 frames)
  feature_pipeline.js  -> fixed-dimension feature vector per frame
  activity_detector.js -> heuristic signing vs. idle classification
  recognition_client.js -> sends feature windows to POST /recognize
  transcript_store.js  -> partial + final transcript state
  app.js               -> orchestrates everything above

Backend (server/)
  config.py                          -> HOLISTIC_RECOGNIZER_MODE env var ('stub' | 'model')
  services/service_factory.py        -> selects stub vs. model inference service at startup
  services/stub_inference_service.py -> mock responses for dev/demo without a trained model
  services/model_inference_service.py -> loads JSON/ONNX artifact, runs inference
  services/gloss_decoder.py          -> collapses frame logits to gloss tokens
  services/language_service.py       -> gloss -> Traditional Chinese text rewrite
  api/recognize.py                   -> POST /recognize handler
  api/schemas.py                     -> request/response schemas

Training (training/)
  preprocess/build_feature_dataset.py -> ingests labeled exports -> feature_dataset.json
  tools/label_sessions.py            -> annotates Export Window / Export Session JSON files
  train/train_tsl_classifier.py      -> BiGRU temporal sequence classifier
  eval/evaluate_tsl_classifier.py    -> evaluation and reports
  export/export_onnx.py              -> exports JSON RNN bundle + optional ONNX
  tune/                              -> hyperparameter and activity threshold tuning
```

### Key model file

`codedemo/mediapipe/models/holistic_landmarker.task` (~14 MB) must be present for browser and Python inference. It is **not** checked in and must be copied separately.

### Backend inference modes (set via `HOLISTIC_RECOGNIZER_MODE`)

- `stub` (default) — mock responses; safe for UI work without a trained model
- `model` — loads a real artifact; requires validated `recognition_model.json` + `labels.txt`

---

## Data Collection SOP

Use **Export Window** for most training samples (one file = one label = one sample):

1. Start the dev server.
2. Sign one complete phrase.
3. Click **Export Window** immediately after finishing.
4. Name files like `taipei101-01.json`, `wallet-01.json`.

Label before training:

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\taipei101-01.json --signer-id signer-a --gloss HOW_TO_GO_TAIPEI_101_STATION --split train
```

Current capture settings: 240-frame export window, 256-frame rolling buffer, resampled to <=160 frames (~8-second phrases).

Current demo labels:
- `HOW_TO_GO_TAIPEI_101_STATION`
- `MY_WALLET_IS_MISSING_WHAT_TO_DO`
- `WHERE_IS_THE_RESTROOM`

---

## Critical Constraints

- **Training and live inference feature logic must stay in sync.** The browser `feature_pipeline.js` normalization and `training/preprocess/` must produce identical features from the same landmarks.
- **Do not implement the full pipeline in one iteration.** Work phase by phase: reproduce -> dataset -> train -> real-time demo.
- Check `codedemo/STATUS.md` before starting work — it is the live coordination board for multi-machine development.
- No trained model artifact is in the repo; the backend defaults to `stub` mode until a validated artifact is deployed.

---

## Windows Tooling (`codedemo/tools/`)

| Script | Purpose |
|--------|---------|
| `holistic_live_dev_server.py` | Dev server with static hosting + `/recognize` proxy |
| `holistic_demo.py` | Serves the `web/holistic-demo/` variant |
| `package_holistic_web.ps1` | Bundles web app + model into `dist\holistic-live-package\` (`-Zip` for archive) |
| `serve_static_site.ps1` | Pure-PowerShell static server with correct MIME types (including `.task`) |
| `holistic_mvp_image.py` | Standalone CLI for single-image inference (no Bazel required) |
