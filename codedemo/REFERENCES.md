# REFERENCES

## Purpose

This file captures the practical engineering conclusions from external
references that directly affect the Taiwan Sign Language to text architecture in
this repo.

## SignAll SDK article

Reference:

* Google Developers Blog, "SignAll SDK Sign Language Interface using MediaPipe is now available for developers", April 14, 2021
* https://developers.googleblog.com/signall-sdk-sign-language-interface-using-mediapipe-is-now-available-for-developers/

Conclusions:

* SignAll validates the same high-level architecture used in this repo:
  camera input, MediaPipe landmarks, smoothing/filtering, then higher-level
  recognition.
* MediaPipe should be treated as the low-level motion capture layer, not the
  TSL recognizer itself.
* Real sign language recognition needs hands, pose, and face together.
  Hand-only pipelines are not enough for production-quality sign language work.
* Single-camera 2D input has different failure modes from richer mocap or 3D
  capture. Models need retraining for that deployment setting.
* The most important gaps for this repo are not in landmark extraction. They
  are in:
  * dataset collection
  * labeling
  * temporal model training
  * decoding to text

Repo actions derived from this reference:

* keep the current Holistic-first architecture
* preserve face, pose, and both hands in the feature pipeline
* collect signer-diverse single-camera data
* keep training-time features aligned with live runtime features
* maintain a staged pipeline:
  * capture
  * smoothing / normalization
  * sequence recognition
  * gloss / text decoding

## MediaPipe hand tracking article

Reference:

* Google Research Blog, "On-Device, Real-Time Hand Tracking with MediaPipe", August 19, 2019
* https://research.google/blog/on-device-real-time-hand-tracking-with-mediapipe/

Conclusions:

* MediaPipe hand tracking is explicitly multi-stage:
  * palm detector
  * hand landmark model
  * optional gesture recognizer
* The detector is not run on every frame. Tracking reuses prior landmark state
  and falls back to detection when tracking confidence drops.
* Body and scene context help hand localization. This is another argument
  against reducing the system to isolated hand-only processing.
* The built-in gesture recognizer layer is aimed at basic static discrete
  gestures for app control, not full sign language understanding.
* Mixed real and synthetic training data improved robustness for hand
  keypoints. This is a useful future direction for our training pipeline.

Repo actions derived from this reference:

* keep confidence-aware tracking and fallback behavior as a design priority
* preserve temporal continuity instead of treating each frame independently
* keep pose context around hand interpretation
* consider mixed real + synthetic augmentation later in the training pipeline
* do not confuse static gesture classification with TSL recognition

## GraphRunner and GestureRecognizer codebase reference

Local references:

* [mediapipe/web/graph_runner/graph_runner.ts](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/mediapipe/web/graph_runner/graph_runner.ts:81)
* [mediapipe/tasks/web/vision/core/vision_task_runner.ts](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/mediapipe/tasks/web/vision/core/vision_task_runner.ts:40)
* [mediapipe/tasks/web/vision/gesture_recognizer/gesture_recognizer.ts](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/mediapipe/tasks/web/vision/gesture_recognizer/gesture_recognizer.ts:74)
* [mediapipe/tasks/web/vision/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/mediapipe/tasks/web/vision/README.md:44)

Conclusions:

* `GraphRunner` is low-level WebAssembly graph runtime plumbing. It is not a
  sign-language or remote-control app by itself.
* The remote-control style pattern is implemented by higher-level tasks such as
  `GestureRecognizer`, which:
  * define graph streams
  * attach listeners
  * convert graph packets into JS outputs
  * expose discrete gesture labels for application actions
* Our repo should borrow the layering pattern, not the task itself as a TSL
  recognizer replacement.
* `GestureRecognizer` is potentially useful as an auxiliary command layer for:
  * start / stop capture
  * segment marking
  * export actions
  * session reset
* `GestureRecognizer` should not replace the Holistic + temporal recognition
  path used for Taiwan Sign Language to text.

Repo actions derived from this reference:

* keep `web/holistic-live` sequence-based
* optionally add a small discrete gesture-command layer for capture workflow
* keep app logic separate from low-level MediaPipe runtime plumbing

## Bottom line

The references all point to the same conclusion:

* MediaPipe is the capture and perception substrate.
* Production TSL quality depends on:
  * better data
  * temporal modeling
  * decoding
  * robust single-camera handling

This repo should continue to invest in:

* dataset collection and labeling
* feature-contract stability
* sequence-model training
* confidence-aware live UX

It should not pivot to a static hand-gesture-only architecture.
