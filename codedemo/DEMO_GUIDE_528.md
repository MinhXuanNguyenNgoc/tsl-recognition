# COMPUTEX TSL Demo Guide - 2026-05-28

## Architecture Truth Check

`ARCHITECTURE.md` is directionally true for the product architecture, but it
must be presented as a layered prototype architecture, not as a claim that every
layer is already production-grade.

What is true today:

* The browser captures camera frames and runs MediaPipe Holistic locally.
* The live app builds structured landmarks, applies smoothing and
  signer-relative normalization, and maintains raw, normalized, and feature
  ring buffers.
* The live feature contract is explicit: `holistic-live.v1`, signer-torso
  relative normalization, linear sequence resampling, and 372-dimensional
  feature frames.
* The frontend can stream partial and final feature windows to `/api/recognize`.
* The backend has a stable recognition API, stub mode, JSON model mode, optional
  ONNX model mode, top-k gloss decoding, and a rule-based language rewrite
  layer.
* The training path can label exported sessions, build a feature dataset, train
  a temporal classifier, evaluate it, and export a backend-loadable artifact.

What should not be overclaimed:

* MediaPipe Holistic is not the sign-language recognizer. It is the perception
  front-end.
* The production TSL model is still model-artifact dependent. The repo does not
  yet contain a blessed signer-diverse trained model.
* The decoder and language layer are currently rule-based and domain-limited,
  not a complete open-vocabulary TSL-to-Chinese translator.
* The demo can show the full technical flow, but recognition accuracy depends on
  the trained labels, signer coverage, lighting, camera framing, and loaded
  model bundle.

Use this framing:

> This system converts camera video into landmarks in the browser, turns those
> landmarks into privacy-preserving temporal features, sends feature windows to
> the recognizer, and displays recognized text or demo content in real time.

Avoid this framing:

> This already understands all Taiwan Sign Language.

## One-Minute Audience Story

The important idea is that the system does not treat the webcam image as text.
It first detects the signer body, hands, and face, then converts motion over time
into compact numerical features. Those features are the input to a trained sign
recognition model. The model predicts glosses, and the language layer converts
those glosses into readable result text for the demo UI.

## Demo Setup

Run the demo page from the repo root:

```powershell
.\.venv311\Scripts\python.exe .\tools\holistic_demo.py --port 8010
```

Open:

```text
http://127.0.0.1:8010/web/holistic-demo/
```

For model-backed recognition, set the model environment before starting the
server:

```powershell
$env:HOLISTIC_RECOGNIZER_MODE="model"
$env:HOLISTIC_MODEL_PATH="C:\full\path\to\recognition_model.json"
$env:HOLISTIC_LABELS_PATH="C:\full\path\to\labels.txt"
.\.venv311\Scripts\python.exe .\tools\holistic_demo.py --port 8010
```

The COMPUTEX demo content area can react to recognized gloss text. For the
Taipei 101 flow, the demo content component is prepared to show
`web/holistic-demo/assets/101_route.svg` when the recognized gloss or text is
`HOW_TO_GO_TAIPEI_101_STATION`.

## Layer-by-Layer Demo Guide

### 1. Frame Acquisition

Audience explanation:

The browser asks for camera permission, reads the webcam stream, and keeps the
video preview in sync with the processing loop.

What to point at:

The live video block. This is the raw signal before recognition.

Current implementation:

* `web/holistic-live/camera.js`
* `web/holistic-live/app.js`
* `web/holistic-demo/index.html`

Truth boundary:

The demo uses a single primary signer and a local camera. Multi-person signing
is outside the current scope.

### 2. MediaPipe Holistic

Audience explanation:

MediaPipe Holistic detects body pose, both hands, and face landmarks on each
accepted frame. This gives the system structured points instead of raw pixels.

What to point at:

The overlay rectangles and tracking indicators around face, body, left hand,
and right hand.

Current implementation:

* `web/holistic-live/inference.js`
* `mediapipe/models/holistic_landmarker.task`

Truth boundary:

Holistic finds landmarks. It does not know TSL meanings by itself. The sign
recognition model comes later.

### 3. Landmark Normalization

Audience explanation:

The same sign can look different if the signer stands closer to the camera or
leans to one side. Normalization recenters and rescales the landmarks around the
signer so the model learns sign structure instead of camera position.

What to point at:

Explain that the visible video remains unchanged, but the data sent to the
model is signer-relative.

Current implementation:

* `web/holistic-live/landmarks.js`
* `web/holistic-live/smoothing.js`
* `web/holistic-live/normalization.js`

Truth boundary:

Normalization improves robustness, but it cannot fully fix bad framing,
occluded hands, or missing face landmarks.

### 4. Temporal Buffering

Audience explanation:

Sign language is motion over time, not a single frame. The app keeps rolling
buffers of recent raw, normalized, and feature frames so it can recognize a
short sequence.

What to point at:

The app is continuously watching recent motion while the signer moves. It does
not wait for a single perfect screenshot.

Current implementation:

* `web/holistic-live/ring_buffer.js`
* `APP_CONFIG.buffers` in `web/holistic-live/config.js`
* Export Window and Export Session flows in `web/holistic-live/app.js`

Truth boundary:

The current buffers are local browser buffers. Long-term storage happens only
through explicit export or future consented logging.

### 5. Feature Extraction

Audience explanation:

The system converts normalized landmarks into a fixed-size vector for each
frame. This includes selected pose, hand, face, quality, and motion features.

What to point at:

This is the layer that turns visual tracking into model input. It is also why
training data must be collected from this same app.

Current implementation:

* `web/holistic-live/feature_pipeline.js`
* `featureContract` in `web/holistic-live/config.js`
* `training/config.py`

Truth boundary:

The current live feature dimension is 372. Training and runtime must stay on
the same feature contract, or model inference should reject the request.

### 6. Signing Activity Detection

Audience explanation:

The app estimates when the signer is actively signing versus idle. That lets it
start collecting a segment when motion begins and finalize the segment after
the signer stops.

What to point at:

The system status changing between idle, signing, collecting, and recognizing.

Current implementation:

* `web/holistic-live/activity_detector.js`
* Activity configuration in `web/holistic-live/config.js`
* Segment state handling in `web/holistic-live/app.js`

Truth boundary:

This is a heuristic detector based on motion, hand visibility, and quality
signals. It is tunable, but not a learned production activity model yet.

### 7. Segment Proposal / Streaming Windowing

Audience explanation:

While signing is active, the app sends overlapping windows for partial results.
When the signer stops, it sends the completed segment for a final result.

What to point at:

The audience sees fast interim feedback, followed by a more stable final result
or content update.

Current implementation:

* `maybeRunRecognition()` in `web/holistic-live/app.js`
* `buildRecognitionPayload()` in `web/holistic-live/app.js`
* `web/holistic-live/recognition_client.js`
* `APP_CONFIG.recognition.requestWindowFrames`
* `APP_CONFIG.recognition.requestStrideFrames`

Truth boundary:

This is streaming windowing, not a full CTC beam-search streaming decoder in
the browser. The backend handles the recognition response for each submitted
window or segment.

### 8. Sign Recognition Model

Audience explanation:

The recognition model receives temporal feature windows and predicts the most
likely sign gloss labels. A gloss is an intermediate sign label, not necessarily
the final displayed sentence.

What to point at:

Explain that the model sees numbers over time, not the camera image. This keeps
the browser lightweight and reduces the need to transmit raw video.

Current implementation:

* `server/services/model_inference_service.py`
* `server/services/service_factory.py`
* `training/train/train_tsl_classifier.py`
* `training/export/export_onnx.py`
* `server/models/model_contract.md`

Truth boundary:

The code path exists, but demo quality depends on loading a trained model bundle
with labels. Without that bundle, the server falls back to stub or mock behavior
depending on configuration.

### 9. Decoder + Language Model

Audience explanation:

The model output is converted into ranked gloss candidates. Then the language
layer turns confident gloss sequences into readable result text.

What to point at:

If the demo shows a route card or large text, explain that the displayed content
is driven by the recognized gloss/text result.

Current implementation:

* `server/services/gloss_decoder.py`
* `server/services/language_service.py`
* `server/api/schemas.py`

Truth boundary:

The current language layer is rule-based and domain-limited. It is appropriate
for controlled demo phrases, but it should not be described as a general LLM
translator for all TSL.

### 10. Text Post-Processing

Audience explanation:

The final layer decides what the user actually sees: partial text, final text,
confidence state, alternatives, and demo-specific content such as route images
or large instruction text.

What to point at:

The result text under the video and the dynamic content row below it.

Current implementation:

* `web/holistic-live/transcript_store.js`
* `web/holistic-live/ui_state.js`
* Result rendering in `web/holistic-live/app.js`
* Demo content mapping in `web/holistic-demo/demo_content.js`

Truth boundary:

Post-processing can improve clarity and presentation, but it should not hide
low confidence. For production, uncertain results need review states or fallback
messages.

## Suggested Live Narration

Use this sequence while showing the demo:

1. "The camera stream stays local in the browser. We start with live frame
   acquisition."
2. "MediaPipe Holistic tracks the signer body, hands, and face. These points are
   the perception layer, not the recognizer."
3. "We normalize the landmarks around the signer, so distance and framing matter
   less."
4. "Because signing is temporal, we keep rolling buffers and extract a
   372-dimensional feature vector for each frame."
5. "The activity detector proposes when a sign segment starts and ends. While
   the signer is moving, overlapping windows can be sent for partial results."
6. "The backend recognition model predicts gloss labels from the feature window.
   A gloss is the machine-readable sign label."
7. "The decoder and language layer turn the gloss into result text. For this
   COMPUTEX demo, recognized results can also drive visual content such as the
   Taipei 101 route image."

## Good Audience Answers

Question: "Does the video go to the backend?"

Answer: "The intended architecture sends compact feature windows, not raw video.
The browser handles camera capture and Holistic landmark extraction locally."

Question: "Is MediaPipe doing the translation?"

Answer: "No. MediaPipe gives us landmarks. The recognition and language layers
above it produce glosses and text."

Question: "Can it understand any TSL sentence?"

Answer: "Not yet. The architecture supports sentence output, but the current
demo should be treated as a controlled-domain prototype until we train and
validate a broader signer-diverse model."

Question: "Why collect training JSON from this app?"

Answer: "The model must be trained on the same feature contract used at runtime.
That avoids a mismatch between offline training and live recognition."

## Demo Risk Notes

* Keep the signer centered with both hands visible when possible.
* Avoid claiming production translation accuracy unless a validated trained
  model is loaded.
* If recognition is not model-backed, describe the UI as demonstrating the
  pipeline and interaction layer, not final recognition accuracy.
* For Taipei 101 content testing, verify that the recognized gloss/text reaches
  the demo content mapping as `HOW_TO_GO_TAIPEI_101_STATION`.

