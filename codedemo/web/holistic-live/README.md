# Holistic Live Web App

This is a static browser app for live webcam inference with MediaPipe
`HolisticLandmarker`.

## Model path

The app currently loads the model from:

* `../../mediapipe/models/holistic_landmarker.task`

This works when the repo root is served as the web root.

## Local run

From the repo root, for the app plus the stub recognizer API:

```powershell
py -3.11 .\tools\holistic_live_dev_server.py
```

Then open:

* `http://localhost:8000/web/holistic-live/`

For static-only hosting without the API:

```powershell
py -3.11 -m http.server 8000
```

Then open:

* `http://localhost:8000/web/holistic-live/`

The app will use `/api/recognize` when available and fall back to mock
responses otherwise.

Webcam access typically requires `localhost` or HTTPS.

## Package for another machine

From the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\package_holistic_web.ps1 -Zip
```

This creates:

* `dist\holistic-live-package\holistic-live\`
* `dist\holistic-live-package\holistic-live-package.zip`

The package includes:

* the web app files
* a local copy of `holistic_landmarker.task`
* a PowerShell static server
* a `run-holistic-live.ps1` launcher for Windows

## Current scope

* start and stop webcam
* browser-side holistic inference
* face, pose, and hand overlay
* mirror toggle
* blendshape toggle
* FPS and latency display
* bounded raw, normalized, and feature buffers
* browser console export for recent feature windows
* in-app export for feature-window and full session JSON artifacts
* auto recognition client with partial and final transcript flow
* confidence-aware transcript review states and alternatives display
* retry and fallback handling for transient recognizer failures
* automatic camera reconnect attempts and restart-safe session reset
* capture guidance panel for framing, lighting, and per-modality tracking status
* transcript review actions for accepting, replacing, or removing committed entries
* explicit gloss-vs-draft transcript display from backend decode responses

## Training export

Use the transcript card buttons:

* `Export Window`: downloads the latest bounded feature window as JSON
* `Export Session`: downloads the full captured session artifact, including raw, normalized, and feature frames

The training-side dataset builder accepts these artifact families:

* flat feature windows with `frames`, `dimension`, and `data`
* recognition-style payloads with a nested `features` object
* session artifacts with `feature_frames`

For scripted inspection, the browser debug object now also exposes:

```javascript
window.holisticLiveDebug.exportFeatureWindowArtifact()
window.holisticLiveDebug.exportSessionArtifact()
```

## Confidence review

The transcript panel now distinguishes between higher-confidence and lower-confidence
recognition output:

* low-confidence partial results show a visible review warning
* alternatives are listed when the backend returns them
* committed entries are marked as `Accepted`, `Check alternatives`, or `Needs review`
* committed entries can be manually accepted, forced back to review, replaced with an alternative, or removed

This is still a UI-level trust boundary, not a production-quality confidence model.

## Decode display

The transcript UI now distinguishes between:

* `Gloss`: the explicit gloss sequence returned by the backend
* `Draft text`: an optional rule-based drafted text rewrite
* `Decoder`: whether the backend is in `gloss-only` or `rule-rewrite` mode

This keeps low-level recognition output separate from any higher-level language rewrite.

## Recognition failure handling

The app now distinguishes between:

* backend timeout
* backend/network failure
* fallback-to-mock in `auto` mode
* request cancellation during reset/stop

In `auto` mode, transient backend failures can fall back to mock recognition while
showing an explicit error-state message so the result is not mistaken for a healthy
backend response.

## Camera recovery

The app now attempts a bounded automatic reconnect if the active webcam stream ends
or the camera device changes underneath the running session.

During recovery:

* the live loop stops cleanly
* the camera is re-requested automatically
* transient state and rolling buffers are reset before the loop resumes
* the UI moves to `Reconnecting camera` or `Restart required` instead of silently stalling

## Capture guidance

The app now includes a dataset-collection guidance panel that summarizes:

* whether face, pose, left hand, and right hand are each tracked cleanly
* whether the current framing is strong enough for useful export
* simple operator guidance for lighting, distance, and hand visibility

This is intended to reduce low-quality session exports before labeling and training.

## Phase 2 verification checklist

After starting the app:

* confirm `Buffer` grows and caps at the configured limit instead of growing forever
* confirm `Feature` becomes a non-zero constant value and stays stable while the app runs
* confirm `Quality` changes when hands or face leave the frame, but the app keeps running

Open browser DevTools and verify:

```javascript
window.holisticLiveDebug.getRawFrames().length
window.holisticLiveDebug.getNormalizedFrames().length
window.holisticLiveDebug.getFeatureFrames().length
```

These counts should grow and then stop at the ring-buffer capacity.

Check that normalized data exists:

```javascript
const normalized = window.holisticLiveDebug.getNormalizedFrames().slice(-1)[0];
normalized.anchors
normalized.normalized.leftHand[0]
```

Check that feature dimensions remain fixed:

```javascript
window.holisticLiveDebug.getFeatureFrames().slice(-5).map((frame) => frame.dimension)
```

Check feature-window export:

```javascript
const windowExport = window.holisticLiveDebug.exportFeatureWindow();
windowExport.data.length === windowExport.frames * windowExport.dimension
```

This should return `true`.

## Known gaps

* face rendering is point-based, not full mesh connectors
* segmentation is not implemented
* the repo backend is still a stub recognizer, not a real TSL decoder
* no real gloss decoder or TSL-to-text backend is in this repo yet
