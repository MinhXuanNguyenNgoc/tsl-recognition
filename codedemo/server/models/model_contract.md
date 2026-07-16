# Holistic Recognition Model Contract

## Purpose

This document defines the minimum contract a real recognition model artifact
must satisfy before it can be loaded by the backend.

The current backend entrypoint is:

* [server/services/model_inference_service.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/services/model_inference_service.py:1)

The validation CLI is:

* [server/tools/validate_model_artifact.py](C:/Users/sam/works/_MiTAC/COMPUTEX-2026/mediapipe.git/server/tools/validate_model_artifact.py:1)

## Required files

To enable model mode, set:

* `HOLISTIC_RECOGNIZER_MODE=model`
* `HOLISTIC_MODEL_PATH=<path to model artifact>`
* `HOLISTIC_LABELS_PATH=<path to labels file>`

Supported artifact families:

1. ONNX model
2. exported JSON RNN bundle

Required artifacts:

* one model artifact file
* one labels file

Labels file format:

* plain text: one gloss label per line, or
* JSON: an array of strings

## Input contract

The backend sends one input tensor to the model.

Expected input:

* dtype: `float32`
* rank: `3`
* shape pattern: `[batch, frames, feature_dimension]`
* batch dimension: expected to be `1` at runtime

Runtime input example:

```text
[1, T, D]
```

Where:

* `T` is the current feature-window frame count
* `D` is the frontend feature dimension produced by
  `web/holistic-live/feature_pipeline.js`

## Output contract

Accepted output shapes:

* `[classes]`
* `[1, classes]`
* `[1, time, classes]`

Interpretation:

* output is treated as logits or class scores
* when rank is `3`, the backend averages over time before decoding
* the final class axis must correspond to the gloss label list

## Label alignment rule

If the ONNX output exposes a static class count, it must match the number of
labels in the labels file.

If the output class count is dynamic or unknown, the backend will skip that
strict check, but decoding still assumes label order matches the model output.

## JSON RNN export contract

The current training stack can export a backend-loadable JSON recurrent model.

Expected fields:

* `model_type = "temporal-rnn-classifier"`
* `feature_dimension`
* `input_frames`
* `hidden_size`
* `temporal_summary_mode`
* `labels`
* `normalization.mean`
* `normalization.std`
* `preprocessing.feature_contract_version`
* `preprocessing.feature_dimension`
* `preprocessing.normalization`
* `preprocessing.sequence_resampling`
* `preprocessing.source`
* `weights.input_weights`
* `weights.hidden_weights`
* `weights.hidden_bias`
* `weights.output_weights`
* `weights.output_bias`

Supported `temporal_summary_mode` values:

* `last`
* `last_mean_max`

Runtime interpretation:

* backend resamples incoming feature windows to `input_frames`
* backend normalizes per feature dimension using exported `mean` and `std`
* backend runs the recurrent tanh model directly from exported weights
* backend builds the classifier summary according to `temporal_summary_mode`
* output logits map to the same label order as `labels`
* backend rejects request preprocessing metadata that does not match the model contract

## Current decoder expectations

The backend currently performs:

* top-k gloss decoding
* explicit gloss-sequence rendering
* optional rule-based Traditional Chinese draft generation when the gloss sequence matches known templates

The response contract now distinguishes:

* `gloss_text`: explicit gloss sequence such as `TODAY WEATHER HOT`
* `draft_text`: optional drafted Traditional Chinese text
* `decoder_mode`: whether the backend returned `gloss-only` or `draft-rewrite`

This is still a placeholder decode layer. A real production decoder can replace
it later without changing the model artifact contract above.

## Validation

Validate an artifact before enabling model mode:

```powershell
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\model.onnx --labels path\to\labels.txt
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.json --labels path\to\labels.txt
```

The validator checks:

* file existence
* labels parsing
* ONNX session loading when the artifact is ONNX
* JSON schema and weight-shape validation when the artifact is JSON
* input rank / output rank expectations
* static class-count vs label-count alignment
* preprocessing metadata presence and compatibility
