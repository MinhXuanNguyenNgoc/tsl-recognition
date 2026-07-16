# Training Scaffold

This directory scaffolds the landmark-sequence training workflow for the
`web/holistic-live` Taiwan Sign Language project.

## Goal

Train a sequence model that consumes feature windows shaped like:

```text
[frames, feature_dimension]
```

and export an ONNX artifact compatible with:

* [server/models/model_contract.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/models/model_contract.md:1)
* [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1)

## Layout

```text
training/
  datasets/
    README.md
  preprocess/
    build_feature_dataset.py
  train/
    train_tsl_classifier.py
  eval/
    evaluate_tsl_classifier.py
  tune/
    tune_rnn_classifier.py
  export/
    export_onnx.py
  common/
    io_utils.py
    schemas.py
  config.py
```

## Workflow

1. Prepare a raw dataset manifest under `training/datasets/`.
2. Use `training/tools/label_sessions.py` to convert exported `web/holistic-live`
   session or window artifacts into labeled dataset entries.
3. Run `preprocess/build_feature_dataset.py` to convert samples into feature
   windows and a label vocabulary.
4. Run `train/train_tsl_classifier.py` to create a training-ready artifact.
5. Run `eval/evaluate_tsl_classifier.py` to inspect the training artifact.
6. Optionally run `tune/tune_activity_thresholds.py` on exported session artifacts to
   tune activity detection against real signer data.
7. Optionally run `tune/tune_rnn_classifier.py` to sweep baseline RNN hyperparameters.
8. Run `export/export_onnx.py` to create the backend model artifact.
9. Validate the exported model bundle with:

```powershell
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\model.onnx --labels path\to\labels.txt
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.json --labels path\to\labels.txt
```

## Collect To Export Process

Use this process when you want to go from live `web/holistic-live` captures to
one backend-loadable trained export.

### 1. Collect exports from `web/holistic-live`

Run the app from the repo root:

```powershell
py -3.11 .\tools\holistic_live_dev_server.py
```

Open:

```text
http://localhost:8000/web/holistic-live/
```

Then collect real signer samples:

* use `Export Window` for one labeled sign per exported JSON
* use `Export Session` when a session contains multiple labeled segments
* keep captures signer-diverse and consistent with the target gloss set

Store the downloaded JSON artifacts somewhere convenient such as `tmp/exports/`.

### 2. Label the exported artifacts

Run the labeler as a module from the repo root:

```powershell
py -3.11 -m training.tools.label_sessions --help
```

Single-window example:

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\hello-window.json --signer-id signer-a --gloss HELLO --split train
```

Session export example with per-segment labels:

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\session-a.json --signer-id signer-a --segment-label segment-1=HELLO --segment-label segment-2=THANK_YOU --split train
```

This writes labeled artifacts under `training/datasets/captures/<signer-id>/`
and updates `training/datasets/manifest.json`.

### 3. Build the feature dataset

```powershell
py -3.11 -m training.preprocess.build_feature_dataset
```

This converts the manifest samples into the normalized feature dataset used by
the trainer.

### 4. Train one artifact

```powershell
py -3.11 -m training.train.train_tsl_classifier
```

This writes the training artifact, typically as
`training/artifacts/model_artifact.json` via the configured output path.

### 5. Evaluate the artifact

```powershell
py -3.11 -m training.eval.evaluate_tsl_classifier
```

Review the reported `top1`, `topk`, and `macro_f1` metrics before promoting the
artifact.

### 6. Export the backend-loadable model bundle

```powershell
py -3.11 -m training.export.export_onnx
```

This always emits:

* `recognition_model.json`
* `labels.txt`
* `export_manifest.json`

If the local `onnx` package is installed, it also emits `recognition_model.onnx`.

### 7. Validate the export with the backend contract

Validate the JSON export:

```powershell
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.json --labels path\to\labels.txt
```

If ONNX was exported, validate that too:

```powershell
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.onnx --labels path\to\labels.txt
```

### 8. Run the backend in model mode

Point the dev server at the validated export:

```powershell
$env:HOLISTIC_RECOGNIZER_MODE="model"
$env:HOLISTIC_MODEL_PATH="C:\full\path\to\recognition_model.json"
$env:HOLISTIC_LABELS_PATH="C:\full\path\to\labels.txt"
py -3.11 .\tools\holistic_live_dev_server.py
```

Then verify `web/holistic-live` is using the real model instead of stub or mock
fallback responses.

## Restart Training

To restart labeling and model training from raw collected JSON exports, remove
only the generated training dataset and artifact outputs:

```powershell
Remove-Item -Recurse -Force .\training\datasets\captures
Remove-Item -Force .\training\datasets\manifest.json
Remove-Item -Recurse -Force .\training\artifacts
```

Keep raw capture folders such as `tsl_data/`. Those files are the source exports
that can be labeled again.

Do not delete:

* `training/config.py`
* `training/tools/label_sessions.py`
* `training/preprocess/`
* `training/train/`
* `training/eval/`
* `training/export/`

After cleanup, label the raw exports again, rebuild the feature dataset, then
train:

```powershell
.\train_json.bat "tsl_data\1-Taipei101\signer_1" HOW_TO_GO_TAIPEI_101_STATION signer_1 train
.\.venv311\Scripts\python.exe -m training.preprocess.build_feature_dataset
.\.venv311\Scripts\python.exe -m training.train.train_tsl_classifier
```

## Current status

This scaffold defines file formats and entrypoints. The dataset builder now
ingests exported `holistic-live` feature windows and feature-frame session
artifacts, and the labeling workflow can convert exported sessions into manifest
entries. The current trainer is a real NumPy recurrent baseline that:

* rescales variable-length sequences to a fixed frame count
* preserves temporal order across the full sequence window
* learns a tanh-RNN classifier with sequence state
* pools `last`, `mean`, and `max` hidden-state summaries before classification
* can emit evaluation reports with confusion matrices, macro-F1, and top-k accuracy
* can run a basic hyperparameter sweep over hidden size, epochs, learning rate, and L2

The export step always emits a JSON backend bundle and can also emit ONNX when
the local `onnx` package is installed.

Example activity-threshold tuning run:

```powershell
py -3.11 .\training\tune\tune_activity_thresholds.py --session .\tmp\session-a.json --session .\tmp\session-b.json
```

This replays the browser activity detector over exported `feature_frames` and
uses `segmentId` as ground truth signing activity labels.

The training stack still does not contain:

* a signer-diverse real dataset in the repo

Those are the next training-side tasks.
