---
title: Holistic Build Plan
parent: MediaPipe Legacy Solutions
nav_order: 7
---

# Holistic Build Plan

This document turns the legacy [Holistic](./holistic.md) solution description
into an implementation plan for this repository.

## Goal

Build a runnable holistic MVP that:

* uses the newer `HolisticLandmarker` task API for product code,
* uses the legacy desktop `holistic_tracking` graph as a baseline reference,
* runs on desktop with webcam, image, and video inputs,
* renders face, pose, and hand landmarks,
* optionally outputs segmentation masks and face blendshapes,
* exposes enough diagnostics to evaluate latency and output quality on demo
  hardware.

## Recommended Implementation Path

There are two viable paths already present in the repo:

* Legacy graph path:
  `mediapipe/graphs/holistic_tracking` and
  `mediapipe/examples/desktop/holistic_tracking`
* Task API path:
  `mediapipe/tasks/cc/vision/holistic_landmarker`,
  `mediapipe/tasks/python/vision/holistic_landmarker.py`, and
  `mediapipe/tasks/web/vision/holistic_landmarker`

Recommendation:

* Use `HolisticLandmarker` as the main application API.
* Keep the legacy `holistic_tracking_cpu` target as a validation baseline.
* Defer graph-level customization unless the task API blocks a required feature.

Reasoning:

* The doc in `docs/solutions/holistic.md` is a legacy solution description.
* The repo already contains newer task implementations for Python, Web, C++, and
  iOS.
* A Python desktop MVP is the fastest route to an end-to-end demo.

## MVP Scope

### Inputs

* Single image
* Video file
* Live webcam stream

### Outputs

* Face landmarks
* Pose landmarks
* Pose world landmarks
* Left and right hand landmarks
* Optional segmentation mask
* Optional face blendshapes
* Annotated preview window
* Optional JSON export per frame

### Non-goals for V1

* Custom calculators
* New trained models
* Multi-person support
* Platform-specific mobile UI
* Full packaging and installer work

## Proposed Repo Layout

Create a dedicated Python example app instead of modifying core task code.

```text
mediapipe/
  examples/
    python/
      holistic_mvp/
        README.md
        __init__.py
        main.py
        config.py
        pipeline.py
        renderer.py
        io_utils.py
        export.py
        schema.py
        assets/
        testdata/
tests/
  holistic_mvp/
    test_schema.py
    test_config.py
    test_static_image_smoke.py
```

Module responsibilities:

* `main.py`: CLI entrypoint and mode selection
* `config.py`: runtime options and defaults
* `pipeline.py`: wrapper around `HolisticLandmarker`
* `renderer.py`: drawing landmarks, masks, labels, and diagnostics
* `io_utils.py`: image, video, and webcam ingest helpers
* `export.py`: JSON and annotated-frame/video export
* `schema.py`: normalized result object independent of task internals

## Build and Validation Baseline

Before building the MVP app, validate that the repo can run the legacy desktop
baseline:

```powershell
bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 `
  //mediapipe/examples/desktop/holistic_tracking:holistic_tracking_cpu
```

If that target does not build, fix environment and dependencies before starting
app work. It is a cheaper failure point than debugging the new app first.

## Milestones

### Milestone 0: Environment Baseline

Deliverables:

* Confirm Bazel toolchain status on the target machine
* Confirm Python runtime and OpenCV availability
* Confirm access to a holistic landmarker model asset
* Confirm the legacy desktop CPU target can build

Exit criteria:

* One command to build the legacy baseline succeeds
* One command to run a static-image or video sanity check succeeds

### Milestone 1: Python MVP Scaffold

Deliverables:

* New `mediapipe/examples/python/holistic_mvp` package
* Minimal CLI with `image`, `video`, and `camera` modes
* Central config object for task options

Exit criteria:

* App starts and validates CLI arguments
* App can load a model path and fail clearly when missing

### Milestone 2: Holistic Pipeline Wrapper

Deliverables:

* `HolisticLandmarker` wrapper in `pipeline.py`
* Support for image mode and video mode first
* Mapping from task result to local normalized schema

Exit criteria:

* App returns face, pose, and hand results on a known test image
* Result mapping is independent from raw task result classes

### Milestone 3: Visualization

Deliverables:

* Landmark renderer for pose, hands, and face
* Optional segmentation overlay
* FPS and mode diagnostics overlay

Exit criteria:

* Annotated image export works
* Video preview renders without blocking basic inference

### Milestone 4: Live Camera Support

Deliverables:

* Webcam ingest path
* Stable render loop
* Clean shutdown and device release behavior

Exit criteria:

* Webcam demo runs continuously on target machine
* No resource leak across repeated runs

### Milestone 5: Export and Evaluation

Deliverables:

* JSON export of normalized results
* Optional annotated video output
* Basic timing logs

Exit criteria:

* A single run can produce both visuals and machine-readable output
* Timing data is sufficient to compare settings on demo hardware

### Milestone 6: Hardening

Deliverables:

* Smoke tests for image and video inputs
* Error handling for missing model, bad input path, and camera failure
* Config presets for speed and quality

Exit criteria:

* Main failure modes are handled predictably
* Regressions are catchable without manual webcam testing

## Backlog

### P0

* Validate legacy `holistic_tracking_cpu` build path
* Add Python MVP package scaffold
* Implement `HolisticLandmarker` wrapper for image mode
* Implement result normalization schema
* Render pose, face, and hand landmarks on still images
* Add model path and confidence options to CLI

### P1

* Add video-file inference mode
* Add webcam live mode
* Add segmentation overlay toggle
* Add JSON export
* Add FPS and latency metrics
* Add smoke tests and fixture-based validation

### P2

* Add face blendshape export and visualization hooks
* Add config presets for low-latency and high-quality modes
* Add simple benchmark script for common demo resolutions
* Add optional web MVP using `tasks/web/vision/holistic_landmarker`

## First Implementation Tickets

### Ticket 1: Establish baseline build

Tasks:

* Build `//mediapipe/examples/desktop/holistic_tracking:holistic_tracking_cpu`
* Document any environment fixes needed on the target machine
* Capture the exact build and run commands in the new example README

Acceptance criteria:

* Legacy CPU example builds successfully
* Known input video can be processed with output video written

### Ticket 2: Create Python app scaffold

Tasks:

* Add `mediapipe/examples/python/holistic_mvp/`
* Add `main.py`, `config.py`, `pipeline.py`, `renderer.py`, `schema.py`
* Add a short `README.md` with setup and sample commands

Acceptance criteria:

* `python -m mediapipe.examples.python.holistic_mvp.main --help` works
* Repo contains a single obvious entrypoint for the MVP

### Ticket 3: Implement static image inference

Tasks:

* Load `HolisticLandmarker` from a supplied model asset path
* Run inference on one image
* Draw annotations and save the result
* Save normalized JSON output

Acceptance criteria:

* One command processes one image into one annotated image and one JSON file
* Missing or invalid model paths fail with actionable errors

### Ticket 4: Implement video and webcam modes

Tasks:

* Add decoded video-file loop
* Add webcam loop
* Add render toggles and graceful exit handling

Acceptance criteria:

* Same entrypoint supports `image`, `video`, and `camera`
* Webcam mode can run interactively without code changes

### Ticket 5: Add diagnostics and presets

Tasks:

* Add FPS tracking
* Add configuration presets
* Add segmentation and blendshape toggles
* Add timing logs for inference and rendering

Acceptance criteria:

* Operator can switch between quality and latency settings without code edits
* Timing numbers are visible enough to compare runs

## Suggested CLI Surface

```text
python -m mediapipe.examples.python.holistic_mvp.main image \
  --model path/to/holistic_landmarker.task \
  --input path/to/image.jpg \
  --output path/to/annotated.png \
  --json path/to/result.json

python -m mediapipe.examples.python.holistic_mvp.main video \
  --model path/to/holistic_landmarker.task \
  --input path/to/video.mp4 \
  --output path/to/annotated.mp4 \
  --preset balanced

python -m mediapipe.examples.python.holistic_mvp.main camera \
  --model path/to/holistic_landmarker.task \
  --camera-id 0 \
  --show-fps \
  --enable-segmentation
```

## Risks

* Model asset acquisition is a real dependency. The app should not hardcode an
  unavailable path.
* Segmentation and blendshapes may reduce throughput enough to matter on demo
  hardware.
* The task API is the correct default, but graph-level customization may still
  be needed if rendering or ROI behavior must match the legacy solution exactly.

## Execution Order

1. Finish the baseline legacy build validation.
2. Add the Python MVP package scaffold.
3. Implement static image inference first.
4. Add rendering and JSON export.
5. Add video mode.
6. Add webcam mode.
7. Add diagnostics and smoke tests.
8. Tune for the target demo machine.
