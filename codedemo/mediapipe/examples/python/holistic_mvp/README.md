# Holistic MVP

This example app builds a desktop MVP on top of
`mediapipe.tasks.python.vision.holistic_landmarker.HolisticLandmarker`.

## Status

The repo-local MVP scaffold is in place. On this machine, the legacy desktop
baseline build is still blocked because `bazel` was not available on `PATH`
when checked on April 27, 2026.

## Planned flow

1. Validate the legacy CPU baseline target:

```powershell
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 `
  //mediapipe/examples/desktop/holistic_tracking:holistic_tracking_cpu
```

2. Run the Python image mode MVP:

```powershell
python -m mediapipe.examples.python.holistic_mvp.main image `
  --model path\to\holistic_landmarker.task `
  --input path\to\image.jpg `
  --output out\annotated.png `
  --json out\result.json
```

3. Run the Python webcam MVP:

```powershell
python -m mediapipe.examples.python.holistic_mvp.main camera `
  --model path\to\holistic_landmarker.task `
  --show-fps
```

## Current scope

* `image` mode writes an annotated image and optional JSON
* `video` mode processes decoded frames and can write an annotated video
* `camera` mode opens a live preview with `q` or `Esc` to quit

## Known gaps

* Segmentation masks are requested from the task API but not yet composited in
  the renderer
* Video mode does not yet emit per-frame JSON
* No benchmark script yet
