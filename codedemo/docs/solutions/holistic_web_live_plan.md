---
title: Holistic Web Live Plan
parent: MediaPipe Legacy Solutions
nav_order: 8
---

# Holistic Web Live Plan

This document turns the Holistic MVP goal into a concrete plan for a browser
app that processes webcam video and shows live inference results.

## Goal

Build a web app that:

* reads live webcam frames in the browser,
* runs MediaPipe `HolisticLandmarker` locally in the browser,
* draws face, pose, and hand landmarks in real time,
* exposes enough controls and diagnostics to be demo-safe on target hardware.

## Recommended Delivery Path

Use a frontend-only implementation first.

Recommendation:

* Run inference in-browser with `@mediapipe/tasks-vision`.
* Use the existing `holistic_landmarker.task` model bundle.
* Serve the app as static files for development and demo use.

Reasoning:

* Lowest latency for live webcam input.
* No backend or streaming infrastructure required.
* Easiest path to a working demo on one machine.
* Aligns with current MediaPipe task APIs instead of legacy JS solutions.

## MVP Scope

### Inputs

* One webcam stream
* Browser camera permission

### Outputs

* Live video preview
* Canvas overlay with:
  * face landmarks
  * pose landmarks
  * left and right hand landmarks
* FPS counter
* Model and camera status text

### Non-goals for V1

* Recording video
* Saving landmarks per frame
* Multi-person support
* Server-side inference
* Authentication or persistence
* Segmentation compositing by default

## Proposed Repo Layout

Create an isolated static app instead of trying to wire this into Bazel first.

```text
web/
  holistic-live/
    README.md
    index.html
    styles.css
    app.js
    config.js
    camera.js
    inference.js
    renderer.js
    model/
      holistic_landmarker.task
```

Module responsibilities:

* `index.html`: app shell and controls
* `styles.css`: layout and visual treatment
* `app.js`: app bootstrap and orchestration
* `config.js`: app defaults and toggles
* `camera.js`: webcam start/stop and frame sizing
* `inference.js`: MediaPipe task loading and frame inference
* `renderer.js`: landmark and overlay drawing

## Runtime Model Strategy

Use a browser-accessible copy of the task model.

Preferred local app path:

* `web/holistic-live/model/holistic_landmarker.task`

Do not rely on loading the model from inside the Python or Bazel flows.
The web app should own its own static model path.

## Core Technical Decisions

### Inference runtime

Use:

* `@mediapipe/tasks-vision`
* `FilesetResolver.forVisionTasks(...)`
* `HolisticLandmarker.createFromOptions(...)`

### Live loop

Use:

* `navigator.mediaDevices.getUserMedia()`
* `requestAnimationFrame()`
* one in-flight inference at a time

The app should skip frames rather than queue work if inference is slower than
camera delivery.

### Rendering

Use:

* `<video>` for camera preview
* `<canvas>` for overlay

Default render approach:

* face landmarks as dense points or contours
* pose landmarks as points and connectors
* hands as points and connectors

### Performance defaults

Start with:

* video size `640x480`
* one-person live mode
* blendshapes off by default unless needed
* segmentation off by default

## Milestones

### Milestone 0: Static App Baseline

Deliverables:

* `web/holistic-live/` scaffold
* static file layout
* local README with run instructions

Exit criteria:

* App shell loads in browser
* UI renders without runtime errors

### Milestone 1: Webcam Preview

Deliverables:

* camera permission flow
* video preview element
* start/stop camera controls

Exit criteria:

* app can open and close webcam reliably
* video preview renders with correct sizing

### Milestone 2: HolisticLandmarker Integration

Deliverables:

* load WASM runtime
* load `holistic_landmarker.task`
* initialize `HolisticLandmarker`

Exit criteria:

* model and runtime load successfully
* app shows clear ready/error state

### Milestone 3: Live Inference Loop

Deliverables:

* frame loop tied to webcam stream
* one-frame-at-a-time inference scheduling
* result object delivery to renderer

Exit criteria:

* live inference runs continuously
* no runaway async queue or browser lockup

### Milestone 4: Overlay Rendering

Deliverables:

* face, pose, and hand landmark drawing
* mirrored preview option
* basic visual legend or status text

Exit criteria:

* landmarks track the user in real time
* overlay alignment is visually correct

### Milestone 5: Controls and Diagnostics

Deliverables:

* FPS readout
* inference timing readout
* blendshape toggle
* mirror toggle
* restart camera button

Exit criteria:

* operator can adjust demo behavior without code changes
* app exposes enough state to debug live failures quickly

### Milestone 6: Demo Hardening

Deliverables:

* browser compatibility notes
* graceful handling of permission denial
* camera disconnect handling
* target hardware performance notes

Exit criteria:

* predictable behavior on the demo machine
* operator instructions are short and sufficient

## Backlog

### P0

* Create `web/holistic-live` scaffold
* Add browser camera preview
* Load `HolisticLandmarker` and model asset
* Run live inference loop
* Draw face, pose, and hand landmarks
* Add FPS and error state

### P1

* Add mirror toggle
* Add blendshape toggle and summary panel
* Add model loading and camera status UI
* Add start/stop controls
* Add mobile-friendly responsive layout

### P2

* Add segmentation toggle
* Add screenshot export
* Add simple side-by-side original/overlay modes
* Add optional recording or JSON logging

## First Implementation Tickets

### Ticket 1: Create static app shell

Tasks:

* add `web/holistic-live/index.html`
* add `styles.css` and `app.js`
* add placeholder controls and status area

Acceptance criteria:

* app page opens cleanly in browser
* layout works on desktop without console errors

### Ticket 2: Wire webcam preview

Tasks:

* add camera permission request
* attach stream to `<video>`
* add start and stop controls

Acceptance criteria:

* webcam opens and closes correctly
* preview aspect ratio stays stable

### Ticket 3: Load MediaPipe task runtime

Tasks:

* load `@mediapipe/tasks-vision`
* resolve WASM files
* load local `holistic_landmarker.task`

Acceptance criteria:

* app can instantiate `HolisticLandmarker`
* model load failures are shown clearly

### Ticket 4: Add live inference and overlay

Tasks:

* run inference in animation loop
* draw pose, face, and hands on canvas
* add simple FPS metric

Acceptance criteria:

* live overlay visibly tracks the user
* inference loop remains responsive

### Ticket 5: Add operator controls

Tasks:

* add mirror toggle
* add blendshape toggle
* add restart camera action
* add visible runtime status

Acceptance criteria:

* demo can be controlled without editing code
* failure states are obvious to the operator

## Suggested Runtime Defaults

* camera width: `640`
* camera height: `480`
* running mode: `VIDEO`
* face blendshapes: `false`
* segmentation: `false`
* mirror preview: `true`

## Suggested Demo Workflow

1. Open the local app in a browser.
2. Click Start Camera.
3. Wait for model-ready status.
4. Stand centered in frame.
5. Use mirror mode for selfie-view if presenting live.

## Risks

* Browser webcam access requires `localhost` or HTTPS in many environments.
* WASM performance may vary across browsers and demo hardware.
* Dense face rendering can reduce FPS more than pose and hand rendering.
* The repo’s Bazel web toolchain is currently noisy on Windows, so static app
  development should avoid depending on it initially.

## Recommended Local Development Path

Use a simple static server first instead of Bazel integration.

Example options:

* Python HTTP server
* VS Code Live Server
* any minimal local static host

Move into repo-integrated build tooling only after the app behavior is stable.

## Execution Order

1. Scaffold `web/holistic-live`.
2. Add webcam preview.
3. Load WASM and model.
4. Add live inference.
5. Add overlay rendering.
6. Add controls and diagnostics.
7. Test on target demo hardware.
