# TASK

## Completed

### Architecture and planning

* [x] Create [ARCHITECTURE.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/ARCHITECTURE.md) for the Taiwan Sign Language to text pipeline
* [x] Create [IMPLEMENTATION_PLAN.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/IMPLEMENTATION_PLAN.md) for `web/holistic-live`

### `web/holistic-live` Phase 1

* [x] Add structured landmark frame construction in [web/holistic-live/landmarks.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/landmarks.js:1)
* [x] Add smoothing and short carry-forward logic in [web/holistic-live/smoothing.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/smoothing.js:1)
* [x] Rewire [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1) to use structured frame objects
* [x] Add frame quality metrics and quality-aware overlay rendering

### `web/holistic-live` Phase 2

* [x] Add signer-relative normalization in [web/holistic-live/normalization.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/normalization.js:1)
* [x] Add bounded rolling buffers in [web/holistic-live/ring_buffer.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/ring_buffer.js:1)
* [x] Add fixed-dimension feature extraction in [web/holistic-live/feature_pipeline.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/feature_pipeline.js:1)
* [x] Expose debug exports for raw, normalized, and feature windows
* [x] Add Phase 2 verification notes to [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)

### `web/holistic-live` Phase 3

* [x] Add heuristic signing activity detection in [web/holistic-live/activity_detector.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/activity_detector.js:1)
* [x] Add transcript storage in [web/holistic-live/transcript_store.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/transcript_store.js:1)
* [x] Add UI state management in [web/holistic-live/ui_state.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/ui_state.js:1)
* [x] Add transcript and recognition UI panels in [web/holistic-live/index.html](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/index.html:1) and [web/holistic-live/styles.css](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/styles.css:1)

### `web/holistic-live` Phase 4

* [x] Add frontend recognition client in [web/holistic-live/recognition_client.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/recognition_client.js:1)
* [x] Wire partial and final transcript request flow in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1)
* [x] Add same-origin dev stub server in [tools/holistic_live_dev_server.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tools/holistic_live_dev_server.py:1)
* [x] Switch frontend recognition mode to `auto` with fallback to mock responses

### Dataset collection

* [x] Add explicit export action for feature-window and full session artifacts in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [web/holistic-live/index.html](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/index.html:1), [web/holistic-live/styles.css](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/styles.css:1), and [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)
* [x] Add low-confidence warning UI and transcript alternatives display in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [web/holistic-live/transcript_store.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/transcript_store.js:1), [web/holistic-live/index.html](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/index.html:1), [web/holistic-live/styles.css](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/styles.css:1), and [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)
* [x] Add retry and fallback handling for recognizer failures in [web/holistic-live/recognition_client.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/recognition_client.js:1), [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [web/holistic-live/config.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/config.js:1), and [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)
* [x] Add camera disconnect recovery and restart hardening in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [web/holistic-live/config.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/config.js:1), and [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)
* [x] Add capture guidance and occlusion-aware tracking feedback in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [web/holistic-live/index.html](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/index.html:1), [web/holistic-live/styles.css](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/styles.css:1), and [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)
* [x] Add transcript review actions for committed entries in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [web/holistic-live/transcript_store.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/transcript_store.js:1), [web/holistic-live/index.html](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/index.html:1), [web/holistic-live/styles.css](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/styles.css:1), and [web/holistic-live/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/README.md:1)

### Backend structure

* [x] Add backend request/response schema parsing in [server/api/schemas.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/api/schemas.py:1)
* [x] Add pluggable inference service contract in [server/services/inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/inference_service.py:1)
* [x] Add stub inference service in [server/services/stub_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/stub_inference_service.py:1)
* [x] Add backend API handler in [server/api/recognize.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/api/recognize.py:1)
* [x] Add model-backed inference service skeleton in [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1)
* [x] Add backend service configuration and selection in [server/config.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/config.py:1) and [server/services/service_factory.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/service_factory.py:1)
* [x] Add backend tests for schema validation and recognition handler behavior in [tests/server/test_recognize_api.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/server/test_recognize_api.py:1)
* [x] Add gloss decoding and basic text rewrite services in [server/services/gloss_decoder.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/gloss_decoder.py:1) and [server/services/language_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/language_service.py:1)
* [x] Add model artifact contract and loader validation in [server/models/model_contract.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/models/model_contract.md:1), [server/tools/validate_model_artifact.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/tools/validate_model_artifact.py:1), and [tests/server/test_model_artifact.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/server/test_model_artifact.py:1)
* [x] Add model-versioned preprocessing compatibility checks between live requests, exported training artifacts, and backend inference in [web/holistic-live/app.js](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/web/holistic-live/app.js:1), [server/api/schemas.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/api/schemas.py:1), [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1), [training/train/train_tsl_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/train/train_tsl_classifier.py:1), and [tests/server/test_model_artifact.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/server/test_model_artifact.py:1)
* [x] Add explicit gloss-vs-draft decode responses in [server/api/schemas.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/api/schemas.py:1), [server/services/language_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/language_service.py:1), [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1), [server/services/stub_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/stub_inference_service.py:1), and [tests/server/test_recognize_api.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/server/test_recognize_api.py:1)
* [x] Replace the simple rewrite layer with a stronger rule-based Traditional Chinese generation path in [server/services/language_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/language_service.py:1), [server/models/model_contract.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/models/model_contract.md:1), and [tests/server/test_language_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/server/test_language_service.py:1)

### Training scaffold

* [x] Scaffold the `training/` workspace for landmark-sequence models in [training/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/README.md:1), [training/config.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/config.py:1), and the `datasets`, `preprocess`, `train`, `eval`, `export`, and `common` modules
* [x] Replace the placeholder feature dataset builder with real `holistic-live` session ingestion in [training/preprocess/build_feature_dataset.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/preprocess/build_feature_dataset.py:1), [training/common/schemas.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/common/schemas.py:1), and [training/datasets/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/datasets/README.md:1)
* [x] Add labeling workflow for exported session artifacts in [training/tools/label_sessions.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/tools/label_sessions.py:1), [training/datasets/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/datasets/README.md:1), and [training/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/README.md:1)
* [x] Replace the placeholder trainer with a recurrent temporal sequence classifier in [training/train/train_tsl_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/train/train_tsl_classifier.py:1), [training/eval/evaluate_tsl_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/eval/evaluate_tsl_classifier.py:1), and [training/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/README.md:1)
* [x] Upgrade the current NumPy RNN baseline to a stronger pooled temporal summary model in [training/train/train_tsl_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/train/train_tsl_classifier.py:1), [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1), [server/models/model_contract.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/models/model_contract.md:1), and [tests/training/test_train_tsl_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/training/test_train_tsl_classifier.py:1)
* [x] Replace the placeholder exporter with a real backend-loadable model bundle in [training/export/export_onnx.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/export/export_onnx.py:1), [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1), and [server/models/model_contract.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/models/model_contract.md:1)
* [x] Add evaluation reports and baseline tuning workflow in [training/eval/evaluate_tsl_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/eval/evaluate_tsl_classifier.py:1), [training/tune/tune_rnn_classifier.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/tune/tune_rnn_classifier.py:1), and [training/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/README.md:1)
* [x] Add optional ONNX export alongside the JSON RNN bundle in [training/export/export_onnx.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/export/export_onnx.py:1), [training/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/README.md:1), and [tests/training/test_export_onnx.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/training/test_export_onnx.py:1)
* [x] Add activity-threshold tuning from exported real session artifacts in [training/tune/tune_activity_thresholds.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/tune/tune_activity_thresholds.py:1), [training/README.md](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/training/README.md:1), and [tests/training/test_tune_activity_thresholds.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/tests/training/test_tune_activity_thresholds.py:1)

## In Progress

* [ ] Replace the model service skeleton with a trained TSL model artifact and production decoding

## To Do

### Backend


### Frontend


### Data and ML workflow

* [ ] Collect signer-diverse single-camera Holistic training data with varied lighting, framing, and background conditions
* [ ] Keep the offline training feature pipeline locked to the live `web/holistic-live` feature contract

### SignAll-informed priorities

* [ ] Preserve hands, pose, and face features together in the production training pipeline
* [ ] Retrain recognition models specifically for single-camera Holistic inputs instead of assuming transfer from richer capture setups
* [ ] Keep the recognizer split into low-level capture, filtering/normalization, sequence recognition, and gloss/text decoding layers

## Update Rule

When a task is completed:

* move it from `To Do` or `In Progress` to `Completed`
* keep the file concise and current
* prefer linking the concrete file that now contains the implementation
