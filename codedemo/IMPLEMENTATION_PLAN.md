# `web/holistic-live` Implementation Plan

## Goal

Turn the existing `web/holistic-live` demo into a browser-first Taiwan Sign
Language to text prototype based on MediaPipe Holistic.

This plan is implementation-facing. It maps the architecture in
[`ARCHITECTURE.md`](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/ARCHITECTURE.md)
onto the current app structure and defines the next modules, data contracts,
phases, and acceptance criteria.

## Current Baseline

The current app already provides:

* webcam capture in `camera.js`
* Holistic model loading in `inference.js`
* a single-frame live loop in `app.js`
* simple point rendering in `renderer.js`
* operator status and metrics in `index.html`

The current app does not yet provide:

* structured landmark frame objects
* smoothing or normalization
* temporal buffers
* signing activity detection
* transcript UI
* recognition model integration
* backend API integration

## Delivery Strategy

Build in six phases:

1. Stabilize the browser-side landmark pipeline.
2. Add temporal state and data export.
3. Add transcript-oriented UI and app state.
4. Add backend recognition integration.
5. Add confidence gating and session controls.
6. Harden for demo use and dataset collection.

Each phase should leave `web/holistic-live/` runnable.

## Target File Layout

Keep the existing files and add the following:

```text
web/
  holistic-live/
    index.html
    styles.css
    app.js
    config.js
    camera.js
    inference.js
    renderer.js
    landmarks.js
    smoothing.js
    normalization.js
    feature_pipeline.js
    ring_buffer.js
    activity_detector.js
    recognition_client.js
    transcript_store.js
    ui_state.js
```

Optional later additions:

```text
server/
  api/
    recognize.py
    schemas.py
```

## Module Plan

## Existing files to evolve

### `web/holistic-live/app.js`

Keep this as the orchestration layer.

New responsibilities:

* build the per-frame landmark object
* run filtering and normalization
* append normalized frames into rolling buffers
* invoke activity detection
* decide when to send windows to recognition
* update partial and final transcript UI

Do not let `app.js` absorb feature math directly. Keep it as wiring code.

### `web/holistic-live/config.js`

Expand this into runtime configuration for:

* camera resolution and FPS targets
* smoothing parameters
* normalization anchors
* sequence window sizes and stride
* activity thresholds
* backend URL
* transcript behavior

### `web/holistic-live/inference.js`

Keep this as the MediaPipe boundary.

New responsibilities:

* construct landmarker with explicit runtime options
* expose a helper that converts raw `detectForVideo` output into a stable app
  shape

### `web/holistic-live/renderer.js`

Keep rendering separate from recognition.

New responsibilities:

* draw quality-aware overlays
* optionally highlight selected feature anchors
* optionally show hand/face/pose visibility state

### `web/holistic-live/index.html`

Extend the UI with transcript and recognition state panels.

Add sections for:

* recognition state
* signing activity
* partial transcript
* final transcript
* confidence
* session controls

## New files to add

### `web/holistic-live/landmarks.js`

Purpose:

* define frame shape helpers
* convert MediaPipe result objects into app-owned structures

Exports:

* `buildLandmarkFrame(result, video, timestampMs, frameId)`
* `countVisibleLandmarks(frame)`
* `selectFaceSubset(frame)`

### `web/holistic-live/smoothing.js`

Purpose:

* remove short jitter and handle missing landmarks

Exports:

* `createLandmarkSmoother(config)`
* `smoothFrame(frame)`

Use simple deterministic smoothing first:

* EMA or One Euro style filter
* short-gap carry-forward for hands

### `web/holistic-live/normalization.js`

Purpose:

* convert smoothed landmarks into signer-relative coordinates

Exports:

* `normalizeFrame(frame, config)`
* `computeBodyAnchors(frame)`

Normalization rules:

* origin at shoulder center
* scale by shoulder width
* preserve relative hand-to-face and hand-to-torso geometry

### `web/holistic-live/ring_buffer.js`

Purpose:

* store rolling temporal windows without array churn

Exports:

* `createRingBuffer(capacity)`
* `push(item)`
* `toArray()`
* `sliceLast(count)`

### `web/holistic-live/feature_pipeline.js`

Purpose:

* turn normalized landmark frames into model-ready feature vectors

Exports:

* `extractFrameFeatures(frame, previousFrame)`
* `extractWindowFeatures(frames)`

V1 features:

* upper-body pose
* both hands
* reduced face subset
* velocity deltas
* inter-hand and hand-to-face distances

### `web/holistic-live/activity_detector.js`

Purpose:

* detect `idle` vs `signing`

Exports:

* `createActivityDetector(config)`
* `update(featureFrame)`

V1 should be heuristic first:

* motion magnitude on wrists, hands, elbows, and head
* face/hand visibility checks

This avoids blocking on a trained model.

### `web/holistic-live/recognition_client.js`

Purpose:

* isolate backend communication

Exports:

* `recognizeWindow(payload)`
* `cancelPendingRequests()`

V1 transport:

* JSON over `fetch`

Later:

* binary feature payloads
* streaming transport if needed

### `web/holistic-live/transcript_store.js`

Purpose:

* manage partial and committed text

Exports:

* `createTranscriptStore()`
* `setPartial(result)`
* `commit(result)`
* `reset()`
* `getSnapshot()`

### `web/holistic-live/ui_state.js`

Purpose:

* centralize view-model state instead of mutating DOM all over `app.js`

Exports:

* `createUiState(initialState)`
* `update(patch)`
* `snapshot()`

## Data Contracts

## Frame object

All downstream browser modules should use one internal frame schema.

```js
{
  frameId: 128,
  timestampMs: 61543.2,
  imageSize: { width: 640, height: 480 },
  pose: [{ x, y, z, visibility }],
  poseWorld: [{ x, y, z, visibility }],
  leftHand: [{ x, y, z }],
  rightHand: [{ x, y, z }],
  face: [{ x, y, z }],
  faceSubset: [{ x, y, z }],
  faceBlendshapes: [{ name, score }],
  quality: {
    poseOk: true,
    leftHandOk: true,
    rightHandOk: false,
    faceOk: true,
    score: 0.84
  }
}
```

## Normalized frame object

```js
{
  frameId: 128,
  timestampMs: 61543.2,
  anchors: {
    shoulderCenter: { x, y, z },
    shoulderWidth: 0.31
  },
  normalized: {
    pose: [...],
    leftHand: [...],
    rightHand: [...],
    face: [...]
  },
  quality: {...}
}
```

## Feature frame object

```js
{
  frameId: 128,
  timestampMs: 61543.2,
  vector: [/* flat numeric feature vector */],
  motion: {
    leftHand: 0.24,
    rightHand: 0.31,
    head: 0.08,
    total: 0.42
  },
  quality: {...}
}
```

## Recognition request

```js
{
  sessionId: "uuid",
  segmentId: "uuid",
  startTimestampMs: 61000,
  endTimestampMs: 62500,
  fps: 24.7,
  features: {
    frames: 32,
    dimension: 196,
    data: [/* flattened floats */]
  },
  quality: {
    leftHandVisibleRatio: 0.91,
    rightHandVisibleRatio: 0.88,
    faceVisibleRatio: 0.95
  }
}
```

## Phase Plan

## Phase 1: Structured Landmark Pipeline

Objective:

Make the current live loop emit stable, app-owned frame objects.

Changes:

* add `landmarks.js`
* add `smoothing.js`
* update `app.js` to build and smooth frames
* update metrics to show frame quality

Acceptance criteria:

* app still starts and stops camera cleanly
* each inference frame produces a structured frame object
* missing hand landmarks do not crash the loop
* visible quality metrics are stable under minor jitter

## Phase 2: Normalization and Rolling Buffers

Objective:

Make the app sequence-aware.

Changes:

* add `normalization.js`
* add `ring_buffer.js`
* add `feature_pipeline.js`
* update `app.js` to maintain raw, normalized, and feature buffers

Acceptance criteria:

* app keeps a bounded rolling history
* feature vectors can be exported for the last `N` frames
* buffer growth remains constant memory

## Phase 3: Activity Detection and Transcript UI

Objective:

Teach the app when signing starts and ends, and show transcript-specific UI.

Changes:

* add `activity_detector.js`
* add `transcript_store.js`
* add `ui_state.js`
* update `index.html` and `styles.css` with transcript panels
* update `app.js` to drive state transitions

UI additions:

* recognition status card
* signing activity indicator
* current segment timer
* partial transcript line
* final transcript list
* clear session button

Acceptance criteria:

* idle vs signing state is visibly reflected in the UI
* partial transcript area is present even before backend integration
* session reset clears transcript state and rolling buffers

## Phase 4: Recognition API Integration

Objective:

Connect the browser pipeline to a backend recognizer.

Changes:

* add `recognition_client.js`
* add config for backend URL and request timing
* update `app.js` to submit feature windows during active signing

V1 behavior:

* coarse activity detection opens a segment
* overlapping windows are sent during active signing
* backend may return partial and final text

Acceptance criteria:

* backend errors do not break camera or overlay loop
* UI distinguishes recognition failure from Holistic failure
* only one or a small bounded number of recognition requests can be in flight

## Phase 5: Confidence and Review UX

Objective:

Make output usable in live demos and data collection sessions.

Changes:

* add confidence display
* add low-confidence warnings
* add copy/export transcript action
* add landmark session export for offline labeling

Acceptance criteria:

* low-confidence output is clearly marked
* operator can export session artifacts without raw video

## Phase 6: Demo Hardening

Objective:

Reduce live failure modes.

Changes:

* camera disconnect handling
* stale-request handling
* degraded mode when one hand is missing
* explicit browser compatibility notes

Acceptance criteria:

* app recovers from transient recognition API errors
* app does not accumulate stale partial transcript state
* operator can restart a session without refreshing the page

## `app.js` Refactor Plan

Keep the app loop but split it into explicit stages.

Target flow:

```text
start camera
  -> ensure landmarker
  -> on each accepted video frame
    -> detectForVideo
    -> buildLandmarkFrame
    -> smoothFrame
    -> normalizeFrame
    -> extractFrameFeatures
    -> push to buffers
    -> update activity detector
    -> maybe submit recognition window
    -> render overlay
    -> update metrics and transcript UI
```

Refactor into small functions:

* `processVideoFrame()`
* `handleLandmarkResult()`
* `updateSequenceState()`
* `maybeRunRecognition()`
* `renderUi()`

## `index.html` Plan

Add these ids:

* `recognitionStatus`
* `activityStatus`
* `confidenceValue`
* `partialTranscript`
* `finalTranscript`
* `segmentDurationValue`
* `clearTranscriptButton`
* `exportLandmarksButton`

Suggested new sections:

* `Recognition`
* `Transcript`
* `Session`

## `styles.css` Plan

Keep the current visual language, but add:

* transcript panel layout
* partial/final text contrast
* confidence badge styles
* activity pulse state
* compact mobile stacking for transcript cards

Do not redesign the app yet. Keep the current layout intact while the feature
surface grows.

## Backend API Plan

V1 backend route:

* `POST /api/recognize`

Request body:

* one segment or one streaming window

Response body:

* `partial`
* `text`
* `confidence`
* `gloss_tokens`
* `segment_id`

Failure handling rules:

* timeout should surface as recognition error only
* frontend should retry only on the next window, not flood retries

## Instrumentation Plan

Track these browser metrics:

* camera FPS
* Holistic latency
* smoothing time
* feature extraction time
* recognition request count
* recognition round-trip latency
* dropped frame count
* buffer fill depth

Show only a subset in UI; keep the rest as console diagnostics first.

## Testing Plan

## Manual test checklist

* start/stop camera repeatedly
* deny camera permission
* unplug or disable camera mid-session
* sign with only one visible hand
* move quickly and check landmark recovery
* leave frame and return
* simulate backend unavailability

## Browser support target

Target first:

* Chrome desktop
* Edge desktop

Later:

* mobile Safari only after desktop pipeline is stable

## Risks and Mitigations

### Risk: Holistic quality is not enough for recognition

Mitigation:

* collect and export normalized landmark sequences early
* keep the architecture compatible with stronger downstream models

### Risk: face mesh is too heavy

Mitigation:

* use a small face subset or blendshape-derived features only

### Risk: app loop becomes too complex

Mitigation:

* keep `app.js` orchestration-only
* move all pure transformations into dedicated modules

### Risk: backend latency causes UI flicker

Mitigation:

* separate partial and final transcript
* ignore stale responses by request or segment id

## Recommended Next Build Order

Implement in this exact order:

1. `landmarks.js`
2. `smoothing.js`
3. `normalization.js`
4. `ring_buffer.js`
5. `feature_pipeline.js`
6. `activity_detector.js`
7. `transcript_store.js`
8. transcript UI in `index.html` and `styles.css`
9. `recognition_client.js`
10. `app.js` wiring and state transitions

This order keeps the camera/inference path working while gradually adding
sequence and transcript behavior.

## Definition of Done for the First Prototype

The first meaningful prototype is complete when:

* the browser app runs Holistic continuously
* it constructs normalized temporal feature windows
* it distinguishes idle from signing
* it can export feature sequences for labeling
* it can send windows to a recognition backend
* it displays partial and final text separately
* it degrades gracefully when landmarks or recognition are low confidence

At that point, `web/holistic-live` will have moved from a landmark viewer to a
real TSL-to-text application shell.
