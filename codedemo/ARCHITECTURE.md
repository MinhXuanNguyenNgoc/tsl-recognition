# Taiwan Sign Language to Text Web App Architecture

## Goal

Build a browser-first application that converts live Taiwan Sign Language (TSL)
from a webcam stream into incremental text output.

The pipeline should:

* run camera capture and MediaPipe Holistic in the browser,
* transform landmarks into stable temporal features,
* recognize glosses, fingerspelling, and non-manual cues,
* decode them into readable Traditional Chinese text,
* expose confidence, latency, and operator-safe fallbacks.

This document assumes the current repo baseline is the static app in
`web/holistic-live/` and extends it into a complete recognition system.

## Scope and Assumptions

### In scope

* single primary signer
* live webcam inference
* browser UI for preview and text output
* optional backend for decoding, language modeling, session logging, and model
  updates
* TSL sentence output, not just isolated gesture labels

### Out of scope for V1

* multi-person signing
* full sign-to-speech avatar feedback
* perfect open-vocabulary recognition
* legal or medical-grade transcription guarantees

### Core constraints

* TSL is not only handshape. It also depends on motion, body pose, head pose,
  mouthing, and facial expression.
* MediaPipe Holistic provides strong body and hand landmarks, but it is not a
  complete sign-language recognizer by itself.
* A practical system needs temporal modeling and language decoding on top of
  Holistic landmarks.

## End-to-End Pipeline

```text
Camera
  -> Frame acquisition
  -> MediaPipe Holistic
  -> Landmark normalization
  -> Temporal buffering
  -> Feature extraction
  -> Signing activity detection
  -> Segment proposal / streaming windowing
  -> Sign recognition model
  -> Decoder + language model
  -> Text post-processing
  -> UI output + optional persistence
```

## Logical Architecture

```text
Browser
  Camera Manager
  Holistic Inference Worker
  Feature Pipeline
  Streaming Decoder Client
  UI Renderer

Backend
  Recognition API
  Sequence Decoder
  Language Model / Re-ranker
  Session Store
  Model Registry

Offline Training Stack
  Dataset ingestion
  Label alignment
  Feature generation
  Model training
  Evaluation
  Model export
```

## Stage 1: Camera Acquisition

### Responsibilities

* request webcam permission with `getUserMedia`
* capture `640x480` or `960x540` video at `24-30 FPS`
* keep preview and inference clocks aligned
* drop frames under load instead of building queues

### Recommended implementation

Use the existing `web/holistic-live/camera.js` pattern:

* preview in `<video>`
* render overlay on `<canvas>`
* inference clock driven by `requestAnimationFrame`

### Output contract

Each frame should carry:

* `frame_id`
* `timestamp_ms`
* `width`
* `height`
* `video_frame`

## Stage 2: MediaPipe Holistic Extraction

### Responsibilities

Run `HolisticLandmarker` on each accepted frame and produce:

* pose landmarks
* world pose landmarks
* left hand landmarks
* right hand landmarks
* face landmarks
* optional face blendshapes if useful

### Why Holistic is the right base

TSL recognition needs:

* both hands, including relative motion
* upper body posture and shoulder orientation
* face and head cues for grammar, negation, questions, and adverbial signals

Holistic is the correct front-end because it preserves those channels in one
consistent body coordinate system.

### V1 runtime decision

Keep Holistic inference in-browser first.

Reasoning:

* lowest demo latency
* no video upload for raw frames by default
* simplest iteration loop with the current `web/holistic-live` app

### Raw landmark output contract

```json
{
  "frame_id": 1824,
  "timestamp_ms": 61543.2,
  "pose_landmarks": [[x, y, z, visibility], "..."],
  "pose_world_landmarks": [[x, y, z, visibility], "..."],
  "left_hand_landmarks": [[x, y, z], "..."],
  "right_hand_landmarks": [[x, y, z], "..."],
  "face_landmarks": [[x, y, z], "..."],
  "face_blendshapes": [{"name": "browInnerUp", "score": 0.21}]
}
```

## Stage 3: Landmark Quality Filtering

Raw landmarks are too noisy to feed directly into recognition.

### Responsibilities

* reject low-visibility joints
* interpolate short landmark dropouts
* smooth jitter
* detect left/right hand swaps or hand loss
* mark frame quality for downstream weighting

### Recommended methods

* visibility thresholding on pose joints
* per-joint exponential moving average or One Euro Filter
* short-gap interpolation for hand landmarks up to `3-5` frames
* confidence mask per modality: `pose_ok`, `left_hand_ok`, `right_hand_ok`,
  `face_ok`

### Output contract

Filtered landmarks plus:

* modality confidence scores
* missing-data mask
* per-frame quality score

## Stage 4: Spatial Normalization

The recognizer must be signer- and camera-robust.

### Responsibilities

Normalize landmarks into a signer-centered coordinate space.

### Recommended normalization pipeline

1. Use shoulder center or mid-hip as body origin.
2. Scale by shoulder width or torso length.
3. Rotate coordinates to stabilize torso orientation when possible.
4. Express hands relative to wrist, elbow, shoulder, and face anchor points.
5. Derive face coordinates relative to nose bridge or head center.

### Why this matters

Without normalization, the model learns camera distance and framing instead of
sign structure.

## Stage 5: Temporal Buffering

Sign language recognition is sequence recognition, not frame classification.

### Responsibilities

Maintain rolling windows of normalized landmark sequences.

### Recommended buffer design

* ring buffer in browser
* window sizes:
  * short window: `8-16` frames for handshape refinement
  * medium window: `24-48` frames for isolated signs
  * long window: `64-128` frames for phrase-level decoding
* stride: `2-4` frames for streaming inference

### Output contract

A time-ordered tensor:

```text
[T, D]
```

Where:

* `T` = number of frames in the current window
* `D` = flattened feature dimension

## Stage 6: Feature Extraction

This stage converts landmarks into recognition-ready features.

### Base features

* normalized 2D pose coordinates
* normalized 3D pose world coordinates where stable
* normalized left and right hand coordinates
* selected face landmarks around eyebrows, eyes, nose, and mouth

### Derived kinematic features

* frame-to-frame velocity
* frame-to-frame acceleration
* joint angles for elbows, wrists, finger flexion proxies
* inter-hand distance
* hand-to-face distances
* hand-to-torso distances
* dominant hand trajectory
* palm orientation proxy
* head tilt and head turn proxy

### Feature selection guidance

Do not use all 468 face points in V1. Use a reduced facial subset or compact
blendshape-like representation. Full face mesh is expensive and easy to
overfit.

### Suggested V1 feature vector groups

* pose: upper-body-focused joints only
* both hands: all 21 joints each
* face: `20-60` key points or compact facial descriptors
* temporal deltas: velocity on hands, wrists, elbows, nose, mouth corners

## Stage 7: Signing Activity Detection

A real app should know when the user is signing versus idle.

### Responsibilities

* separate signing from non-signing frames
* reduce false positives
* reset the decoder between utterances

### Recommended implementation

A lightweight streaming classifier operating on recent motion features:

* class `idle`
* class `signing`
* optional class `transition`

### Trigger behavior

* start buffering aggressively when `signing_prob > threshold`
* finalize an utterance after `idle` persists for `N` frames

## Stage 8: Sequence Segmentation

There are two viable strategies.

### Option A: Explicit segmentation first

Pipeline:

* detect utterance boundaries
* run recognizer on each detected segment

Pros:

* simpler debugging
* easier dataset labeling

Cons:

* boundary errors hurt accuracy

### Option B: Continuous streaming decoding

Pipeline:

* run streaming recognizer on overlapping windows
* emit partial token hypotheses

Pros:

* better user experience
* more natural live text output

Cons:

* more complex decoder state management

### Recommendation

Start with hybrid behavior:

* use activity detection for coarse utterance boundaries
* run overlapping window inference inside active segments

## Stage 9: Sign Recognition Model

This is the core learned model above Holistic.

### Recognition targets

The model should predict one of:

* gloss tokens
* fingerspelled characters
* special grammatical tokens
* blank / transition tokens

### Preferred modeling strategy

Use a landmark-sequence model, not an RGB video model, for V1.

Reasoning:

* cheaper to train and run
* smaller data requirement than raw-video transformers
* better fit for the current MediaPipe-based app
* easier privacy story

### Recommended model families

#### V1 baseline

Temporal Convolution Network or BiLSTM/GRU over landmark features.

Use when:

* dataset is moderate
* fast iteration is the priority

#### V2 stronger model

Spatial-temporal Transformer or ST-GCN over landmark graphs.

Use when:

* larger labeled dataset is available
* sentence-level recognition accuracy matters more than implementation
  simplicity

### Recommended V1 architecture

```text
Input sequence [T, D]
  -> Linear projection
  -> 1D temporal conv blocks
  -> BiGRU or Transformer encoder
  -> Token logits per timestep
```

Train with:

* CTC for alignment-light gloss prediction, or
* encoder-decoder loss if aligned sentence pairs are available

### Why gloss-first is recommended

TSL to written Chinese is not a direct word-for-word mapping. A gloss layer
gives a cleaner intermediate representation.

Recommended sequence:

* landmarks -> gloss/fingerspelling tokens -> written text

## Stage 10: Decoder and Language Layer

The recognizer output should not be shown directly as final text.

### Responsibilities

* collapse framewise logits into token hypotheses
* combine gloss tokens into a sentence
* handle ambiguity with language priors
* rewrite into readable Traditional Chinese

### Decoder layers

#### Layer 1: acoustic-style sequence decoder

* CTC beam search or token beam search
* outputs top-k gloss sequences with scores

#### Layer 2: linguistic re-ranker

* domain lexicon
* TSL gloss constraints
* signer-independent heuristics

#### Layer 3: text generation / rewrite

Convert gloss sequence into final Traditional Chinese text.

This can be:

* rule-based in V1 for fixed domains, or
* LLM-assisted or seq2seq in V2

### Example

```text
Gloss hypothesis:
  TODAY WEATHER HOT

Traditional Chinese text output:
  [example localized sentence meaning "The weather is hot today."]
```

### Recommendation

For an initial production-grade path:

* keep recognition deterministic
* keep final text rewrite constrained
* never let a general LLM interpret raw landmarks directly

## Stage 11: UI Output Layer

### Responsibilities

Display:

* live camera preview
* landmark overlay
* system state
* partial transcript
* finalized transcript
* confidence and low-confidence warnings

### UI states

* `idle`
* `camera_ready`
* `holistic_ready`
* `listening`
* `signing_detected`
* `decoding`
* `partial_text`
* `final_text`
* `low_confidence`
* `error`

### Text output strategy

Separate:

* partial line: unstable, live-updating
* committed line: finalized utterances only

This avoids flicker and gives the user a clear trust boundary.

## Stage 12: Persistence and Analytics

Optional, but useful for iteration.

### Save per session

* timestamps
* decoded text
* top-k glosses
* confidence scores
* client FPS and latency
* signer opt-in metadata

### Do not save by default

* raw camera video
* raw face mesh unless explicitly required and consented

### Preferred stored artifact

Compressed landmark sequences with labels. They are much cheaper and safer than
full video.

## Browser vs Backend Split

## Option 1: Fully in-browser

Pipeline:

* camera
* Holistic
* feature extraction
* recognition model
* decoder
* text output

Pros:

* lowest latency
* best privacy
* simplest deployment for demos

Cons:

* model size constraints
* harder updates
* weaker decoding resources

## Option 2: Hybrid recommended architecture

Pipeline:

* browser: camera, Holistic, filtering, normalization, feature extraction
* backend: sequence model, beam decoder, language rewrite, logging

Pros:

* browser stays lightweight
* no raw frames need to leave the device
* easier to update recognition models
* easier to use stronger decoders and language models

Cons:

* network latency
* backend infrastructure required

## Recommendation

Use hybrid architecture for the real app:

* keep raw video and landmark extraction local in browser
* send only compact temporal feature windows or normalized landmark sequences to
  backend recognition APIs

This is the best tradeoff for privacy, performance, and maintainability.

## Recommended Repo-Level Component Layout

```text
web/
  holistic-live/
    index.html
    app.js
    camera.js
    inference.js
    renderer.js
    feature_pipeline.js
    activity_detector.js
    stream_decoder_client.js
    transcript_store.js

server/
  api/
    recognize.py
    decode.py
    schemas.py
  models/
    tsl_stream_model.onnx
    gloss_decoder/
  services/
    recognition_service.py
    language_service.py

training/
  datasets/
  preprocess/
  features/
  train/
  eval/
  export/
```

## Data Contracts

### Browser to backend request

```json
{
  "session_id": "uuid",
  "segment_id": "uuid",
  "start_timestamp_ms": 100234,
  "end_timestamp_ms": 102184,
  "fps": 25.8,
  "features": {
    "frames": 48,
    "layout": "T,D",
    "data": "packed float array or binary tensor"
  },
  "quality": {
    "left_hand_visible_ratio": 0.94,
    "right_hand_visible_ratio": 0.88,
    "face_visible_ratio": 0.91
  }
}
```

### Backend response

```json
{
  "segment_id": "uuid",
  "partial": false,
  "gloss_tokens": [
    {"token": "TODAY", "score": 0.91},
    {"token": "WEATHER", "score": 0.87},
    {"token": "HOT", "score": 0.82}
  ],
  "text": "[example Traditional Chinese sentence]",
  "confidence": 0.84,
  "alternatives": [
    {"text": "[alternative Traditional Chinese sentence]", "confidence": 0.71}
  ]
}
```

## Model Training Pipeline

A usable app depends more on data quality than on frontend code.

### Dataset requirements

You need TSL training data with:

* signer video
* sentence or gloss labels
* ideally signer diversity
* ideally domain coverage and fingerspelling examples

### Offline pipeline

1. Ingest labeled TSL videos.
2. Run the same Holistic extractor offline.
3. Normalize landmarks using the same online rules.
4. Generate temporal features.
5. Train activity detector.
6. Train sign/gloss recognizer.
7. Train or define gloss-to-text layer.
8. Evaluate by signer-independent split.
9. Export model to ONNX or TensorFlow Lite.

### Critical rule

Training and inference feature logic must match exactly. Do not maintain one
normalization pipeline for notebooks and another for the web app.

## Evaluation Plan

### Recognition metrics

* gloss error rate
* token F1
* sentence accuracy
* character error rate on Traditional Chinese output
* latency to first partial token
* latency to final transcript

### Robustness slices

* different camera distances
* cluttered backgrounds
* left-handed signers
* faster signing speed
* partial hand occlusion
* low light

### Failure analysis buckets

* handshape confusion
* left/right hand confusion
* motion-path confusion
* facial-expression miss
* segmentation boundary error
* decoder language rewrite error

## Performance Budget

### Browser target

* camera preview: `24-30 FPS`
* Holistic inference: `15-30 FPS` depending on hardware
* feature extraction: under `3 ms/frame`
* uplink payload: features only, not images
* partial transcript latency: under `500 ms`
* final transcript latency: under `1.5 s` after utterance end

### Load-shedding rules

* reduce input resolution first
* reduce face feature dimensionality second
* increase inference stride third
* never allow unbounded frame queues

## Privacy and Safety

### Default policy

* do inference on-device where possible
* transmit landmarks/features instead of raw video
* save data only with explicit consent

### User-facing warnings

* text may be approximate
* proper nouns and rare signs may fail
* not for high-risk interpretation scenarios

## Suggested Implementation Phases

### Phase 1: Holistic to structured landmarks

Extend `web/holistic-live/` to emit filtered landmark frames and diagnostics.

Deliverables:

* frame schema
* quality filtering
* normalization
* rolling sequence buffer

### Phase 2: Landmark recorder and offline trainer

Build dataset tooling before live recognition.

Deliverables:

* browser landmark export
* offline training scripts
* initial isolated-sign baseline

### Phase 3: Streaming recognizer

Add sequence model inference and partial decoding.

Deliverables:

* activity detector
* streaming segmenter
* recognizer API or local model runner
* partial and final transcript UI

### Phase 4: TSL text generation

Add gloss-to-text conversion and domain adaptation.

Deliverables:

* lexicon
* constrained decoder
* Traditional Chinese rewrite layer

### Phase 5: Production hardening

Deliverables:

* confidence gating
* telemetry
* session review tooling
* model rollout and rollback

## Concrete V1 Recommendation

If the goal is to get to a credible prototype quickly, build this exact path:

1. Reuse `web/holistic-live/` for camera + Holistic.
2. Add landmark filtering, normalization, and rolling buffers in-browser.
3. Export normalized landmark sequences for a labeled TSL dataset.
4. Train a gloss-level temporal model on landmark sequences.
5. Serve that model behind a backend `/recognize` API.
6. Send browser-extracted feature windows to the backend.
7. Decode to glosses first, then rewrite into Traditional Chinese text.
8. Show partial and final transcripts separately with confidence indicators.

This is the shortest path that is technically coherent, compatible with the
current repo, and realistic for TSL recognition.

## Summary

MediaPipe Holistic should be treated as the perception front-end, not the full
TSL solution. The complete system is:

* camera capture
* Holistic landmark extraction
* filtering and normalization
* temporal feature construction
* signing activity detection
* sequence recognition
* gloss decoding
* Traditional Chinese text generation
* confidence-aware UI output

That architecture gives you a practical foundation for a Taiwan Sign Language to
text web app built on the current `web/holistic-live` baseline.
