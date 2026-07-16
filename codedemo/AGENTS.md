# Agent Handoff Notes

This repo is being used for a Taiwan Sign Language prototype built around
`web/holistic-live` plus the local Python backend in `server/`.

## Agent Startup Protocol

On every new agent launch, start here in this exact order:

1. Read `AGENTS.md`.
2. Read `STATUS.md`.
3. Read `TASK.md`.
4. Run `git status --short` and `git branch --show-current`.
5. If `STATUS.md` shows an active owner for the area you plan to edit, do not
   overlap that work unless explicitly directed.

Interpretation rules:

* `AGENTS.md` is the stable repo guide.
* `STATUS.md` is the live coordination board and the main answer to "where do I
  start right now?"
* `TASK.md` is the longer-lived implementation backlog and completion log.

Before beginning new work:

* claim the task in `STATUS.md`
* note your machine or agent name
* note the branch name
* note the scope you intend to touch

Before ending a work session:

* update `STATUS.md` with current state, blockers, and next step
* commit and push if the work is in a good state for another machine to pick up

## Current Working Branch

Use branch:

```text
rectangle
```

Recent relevant commits:

```text
cf5354827 feat: add labeled rectangle overlay
ec002a82a feat: harden holistic live workflow
02c72398c feat: upgrade temporal model export
103eb44d0 feat: add activity threshold tuning
6255f048e feat: refine transcript decode flow
```

## Current Product State

The `web/holistic-live` app currently has:

* rectangle overlays for `Face`, `Body`, `Left hand`, and `Right hand`
* per-region labels with percentage scores
* a compact top-right result overlay that shows the latest recognized text
* visible `Export Window`, `Export Session`, and `Clear Session` buttons in the top control bar

Important UI detail:

* the old transcript UI is intentionally hidden
* transcript-related DOM nodes still exist in a hidden support section because `app.js`
  still uses them for state plumbing
* do not delete that hidden support DOM unless you also refactor the transcript logic in
  `web/holistic-live/app.js`

## What Is Still In Progress

The main open task in [TASK.md](./TASK.md) is:

* `Replace the model service skeleton with a trained TSL model artifact and production decoding`

Interpretation:

* the runtime and contract scaffolding mostly exist already
* the remaining concrete work is to produce a real trained export, validate it, run the
  backend in `model` mode, and verify end-to-end recognition from `web/holistic-live`

Also still open in `TASK.md`:

* collect signer-diverse single-camera training data
* keep the offline feature pipeline locked to the live feature contract
* preserve hands + pose + face in the production training path

## How To Run Locally

From the repo root:

```powershell
py -3.11 .\tools\holistic_live_dev_server.py
```

Open:

```text
http://localhost:8000/web/holistic-live/
```

Notes:

* the app expects `mediapipe/models/holistic_landmarker.task`
* the dev server serves both the frontend and `/api/recognize`
* the server currently binds to `127.0.0.1`

Static-only fallback:

```powershell
py -3.11 -m http.server 8000
```

## Backend Model Mode

The backend service selector is in:

* `server/services/service_factory.py`
* `server/services/model_inference_service.py`

To run with a real model:

```powershell
$env:HOLISTIC_RECOGNIZER_MODE="model"
$env:HOLISTIC_MODEL_PATH="C:\full\path\to\recognition_model.json"
$env:HOLISTIC_LABELS_PATH="C:\full\path\to\labels.txt"
py -3.11 .\tools\holistic_live_dev_server.py
```

If using ONNX instead of the JSON export, point `HOLISTIC_MODEL_PATH` at the
`.onnx` file and ensure `onnxruntime` is installed.

## Training / Export Workflow

Use module invocation from the repo root. Do not run the file paths directly for
training scripts, because direct execution can break imports.

Correct pattern:

```powershell
py -3.11 -m training.tools.label_sessions --help
py -3.11 -m training.preprocess.build_feature_dataset
py -3.11 -m training.train.train_tsl_classifier
py -3.11 -m training.eval.evaluate_tsl_classifier
py -3.11 -m training.export.export_onnx
```

Labeling examples:

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\hello-window.json --signer-id signer-a --gloss HELLO --split train
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\session-a.json --signer-id signer-a --segment-label segment-1=HELLO --segment-label segment-2=THANK_YOU --split train
```

Validation:

```powershell
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.json --labels path\to\labels.txt
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.onnx --labels path\to\labels.txt
```

See also:

* `training/README.md`
* `training/datasets/README.md`
* `server/models/model_contract.md`

## Deployment Notes

For another machine that already has the repo checked out:

* do not copy the whole workspace unless necessary
* copy only:
  * `mediapipe/models/holistic_landmarker.task` if missing
  * the trained export bundle: `recognition_model.json` or `recognition_model.onnx`
  * `labels.txt`
  * optionally `export_manifest.json`

Target machine setup:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If using ONNX:

```powershell
pip install onnxruntime
```

## Local Workspace Hygiene

This workspace often contains local junk that should not be treated as source:

* `__pycache__/`
* `.venv311/`
* `.bazel_root/`
* `.mplconfig/`
* `dist/`
* `tmp/`
* `bazel-*`

There may also be untracked local helper files like:

* `CLAUDE.md`
* `REFERENCES.md`
* `MODULE.bazel.master`
* `MODULE.bazel.sam`

Do not assume untracked files are intended for commit unless the user explicitly
asks for them.

## Current Uncommitted Changes To Be Aware Of

At the time of this handoff, there are known local edits not yet committed:

* `training/README.md` contains the added collect-to-export runbook
* `web/holistic-live/index.html` contains the restored visible export buttons in the top control bar

If those changes matter to your task, inspect them before editing nearby code.

## Practical Guidance For Future Work

When continuing feature work:

* prefer keeping `web/holistic-live/app.js` as orchestration, not a dumping ground
* keep renderer-only UI work in `web/holistic-live/renderer.js`, `index.html`, and `styles.css`
* avoid deleting hidden transcript support DOM until the transcript state logic is actually refactored
* prioritize closing the real-model task before broad new backend abstractions

When editing talk documents:

* keep `SPEECH.md` and `SPEECH_TW.md` synchronized
* if one is updated materially, update the other in the same work session
* avoid Simplified Chinese wording in `SPEECH_TW.md`; use Taiwan Traditional Chinese phrasing

When updating progress:

* keep `TASK.md` current
* keep `STATUS.md` current for active multi-machine coordination
* move completed items out of `In Progress`
* link the concrete implementation files
