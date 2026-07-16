# Dataset Manifest

Create `training/datasets/manifest.json` with a structure like:

```json
{
  "samples": [
    {
      "sample_id": "sample-0001",
      "signer_id": "signer-a",
      "gloss": "HELLO",
      "source": "captures/signer-a/sample-0001.json",
      "split": "train"
    }
  ]
}
```

Field rules:

* `sample_id`: unique sample identifier
* `signer_id`: signer identifier for split analysis
* `gloss`: target gloss label
* `source`: path to the source sample artifact
* `split`: one of `train`, `val`, or `test`

The `source` file is expected to eventually contain exported feature windows or
captured landmark/session artifacts.

Accepted `source` JSON formats:

1. Flat feature window export

```json
{
  "frames": 32,
  "dimension": 372,
  "data": [0.12, -0.04, 0.33]
}
```

2. Recognition-style request payload

```json
{
  "sessionId": "session-1",
  "segmentId": "segment-7",
  "startTimestampMs": 1000,
  "endTimestampMs": 2200,
  "features": {
    "frames": 32,
    "dimension": 372,
    "data": [0.12, -0.04, 0.33]
  }
}
```

3. Full feature-frame session export

```json
{
  "feature_frames": [
    {
      "frameId": 101,
      "timestampMs": 1000,
      "dimension": 372,
      "vector": [0.12, -0.04, 0.33]
    }
  ]
}
```

Preprocess behavior:

* resolves `source` relative to `training/datasets/manifest.json`
* validates that every sample uses the configured feature dimension
* pads short samples to `min_frames` by repeating the last frame
* downsamples long samples to `max_frames` while preserving temporal coverage

## Labeling workflow

Use `training/tools/label_sessions.py` to turn exported `web/holistic-live`
artifacts into labeled training samples and manifest entries.

Single-window example:

```powershell
py -3.11 .\training\tools\label_sessions.py --input .\tmp\window.json --signer-id signer-a --gloss HELLO
```

Session export example with per-segment labels:

```powershell
py -3.11 .\training\tools\label_sessions.py --input .\tmp\session.json --signer-id signer-a --segment-label segment-1=HELLO --segment-label segment-2=THANK_YOU
```

Behavior:

* writes labeled sample artifacts under `training/datasets/captures/<signer-id>/`
* appends or updates `training/datasets/manifest.json`
* splits session exports by `feature_frames[].segmentId`
* writes per-segment artifacts in a format that the preprocess step can ingest

## Reset generated dataset files

`training/datasets/captures/` and `training/datasets/manifest.json` are generated
from raw exports. Remove them when you want to restart labeling from scratch:

```powershell
Remove-Item -Recurse -Force .\training\datasets\captures
Remove-Item -Force .\training\datasets\manifest.json
```

Keep raw export folders such as `tsl_data/`; they are the inputs used to rebuild
the manifest and labeled captures.
