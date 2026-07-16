# Model Assets

The backend can load a real recognition model when these environment variables
are set:

* `HOLISTIC_RECOGNIZER_MODE=model`
* `HOLISTIC_MODEL_PATH=<absolute or relative path to .onnx model>`
* `HOLISTIC_LABELS_PATH=<absolute or relative path to labels file>`

Label file format:

* one gloss label per line, or
* a JSON array of strings

Expected model input:

* shape compatible with `[1, frames, feature_dimension]`
* float32 feature windows produced by the frontend pipeline

Expected model output:

* logits shaped like `[1, classes]`, `[classes]`, or `[1, time, classes]`

If `HOLISTIC_RECOGNIZER_MODE=auto`, the backend will try the configured model
first and fall back to the stub recognizer when the model is unavailable.
