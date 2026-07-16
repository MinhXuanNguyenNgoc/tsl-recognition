from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from server.api.schemas import RecognitionRequest, RecognitionResponse
from server.services.gloss_decoder import decode_top_k
from server.services.inference_service import InferenceService
from server.services.language_service import GlossSequenceLanguageService


class ModelLoadError(RuntimeError):
    """Raised when a configured recognition model cannot be loaded."""


class RequestCompatibilityError(ValueError):
    """Raised when a runtime request does not match the loaded model contract."""


@dataclass(slots=True)
class ModelArtifactInfo:
    input_name: str
    input_shape: list[Any]
    output_name: str
    output_shape: list[Any]
    label_count: int
    top_k: int
    model_format: str
    preprocessing: dict[str, Any] | None = None


@dataclass(slots=True)
class JsonRnnArtifact:
    feature_dimension: int
    hidden_bias: np.ndarray
    hidden_size: int
    hidden_weights: np.ndarray
    input_frames: int
    input_weights: np.ndarray
    labels: list[str]
    mean: np.ndarray
    output_bias: np.ndarray
    output_weights: np.ndarray
    preprocessing: dict[str, Any]
    std: np.ndarray
    temporal_summary_mode: str


class ModelInferenceService(InferenceService):
    """Inference service backed by a real model artifact when available."""

    def __init__(
        self,
        *,
        labels: list[str],
        top_k: int = 3,
        artifact_info: ModelArtifactInfo | None = None,
        model_format: str,
        onnx_session: Any | None = None,
        json_artifact: JsonRnnArtifact | None = None,
    ):
        self._onnx_session = onnx_session
        self._json_artifact = json_artifact
        self._labels = labels
        self._top_k = max(1, top_k)
        self._language_service = GlossSequenceLanguageService()
        self.artifact_info = artifact_info
        self._model_format = model_format

    @classmethod
    def from_paths(
        cls, model_path: Path | None, labels_path: Path | None, top_k: int = 3
    ) -> "ModelInferenceService":
        if model_path is None:
            raise ModelLoadError("HOLISTIC_MODEL_PATH is not configured.")
        if not model_path.exists():
            raise ModelLoadError(f"Configured model path does not exist: {model_path}")

        suffix = model_path.suffix.lower()
        if suffix == ".json":
            return cls._from_json_export(model_path=model_path, labels_path=labels_path, top_k=top_k)

        if labels_path is None:
            raise ModelLoadError("HOLISTIC_LABELS_PATH is not configured.")
        if not labels_path.exists():
            raise ModelLoadError(f"Configured labels path does not exist: {labels_path}")

        return cls._from_onnx(model_path=model_path, labels_path=labels_path, top_k=top_k)

    @classmethod
    def _from_onnx(
        cls, *, model_path: Path, labels_path: Path, top_k: int
    ) -> "ModelInferenceService":
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelLoadError(
                "onnxruntime is not installed. Install it before enabling ONNX model mode."
            ) from exc

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        labels = load_labels(labels_path)
        if not labels:
            raise ModelLoadError(f"No labels were loaded from: {labels_path}")
        artifact_info = validate_model_session(session, labels, top_k=top_k)
        return cls(
            onnx_session=session,
            labels=labels,
            top_k=top_k,
            artifact_info=artifact_info,
            model_format="onnx",
        )

    @classmethod
    def _from_json_export(
        cls, *, model_path: Path, labels_path: Path | None, top_k: int
    ) -> "ModelInferenceService":
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        labels = load_labels(labels_path) if labels_path else []
        artifact, artifact_info = validate_json_rnn_export(payload, labels=labels, top_k=top_k)
        return cls(
            json_artifact=artifact,
            labels=artifact.labels,
            top_k=top_k,
            artifact_info=artifact_info,
            model_format="json-rnn",
        )

    def recognize(self, request: RecognitionRequest) -> RecognitionResponse:
        self._validate_request_preprocessing(request)
        feature_tensor = np.asarray(request.features.data, dtype=np.float32).reshape(
            1, request.features.frames, request.features.dimension
        )

        if self._model_format == "onnx":
            class_scores = self._run_onnx(feature_tensor)
        elif self._model_format == "json-rnn":
            class_scores = self._run_json_rnn(feature_tensor)
        else:
            raise RuntimeError(f"Unsupported model format: {self._model_format}")

        probabilities = _softmax(class_scores)
        gloss_tokens, alternatives = decode_top_k(
            probabilities=probabilities,
            labels=self._labels,
            top_k=self._top_k,
        )

        decoded = (
            self._language_service.render_partial(gloss_tokens)
            if request.partial
            else self._language_service.render_final(gloss_tokens)
        )

        return RecognitionResponse(
            segment_id=request.segment_id,
            partial=request.partial,
            text=decoded.text,
            draft_text=decoded.draft_text,
            gloss_text=decoded.gloss_text,
            decoder_mode=decoded.decoder_mode,
            confidence=float(gloss_tokens[0].score if gloss_tokens else 0.0),
            gloss_tokens=gloss_tokens,
            alternatives=alternatives,
        )

    def _run_onnx(self, feature_tensor: np.ndarray) -> np.ndarray:
        input_name = self._onnx_session.get_inputs()[0].name
        expected_frames = self._onnx_session.get_inputs()[0].shape[1]
        if isinstance(expected_frames, int) and feature_tensor.shape[1] != expected_frames:
            resampled = _resample_feature_tensor(feature_tensor[0], expected_frames)
            feature_tensor = resampled[np.newaxis, :]
        outputs = self._onnx_session.run(None, {input_name: feature_tensor})
        if not outputs:
            raise RuntimeError("Model session returned no outputs.")
        logits = np.asarray(outputs[0], dtype=np.float32)
        return _collapse_logits(logits)

    def _run_json_rnn(self, feature_tensor: np.ndarray) -> np.ndarray:
        artifact = self._json_artifact
        if artifact is None:
            raise RuntimeError("JSON RNN artifact is not loaded.")
        if feature_tensor.shape[2] != artifact.feature_dimension:
            raise RequestCompatibilityError(
                f"Feature dimension mismatch: got {feature_tensor.shape[2]}, "
                f"expected {artifact.feature_dimension}."
            )
        sequence = _resample_feature_tensor(feature_tensor[0], artifact.input_frames)
        normalized = (sequence - artifact.mean.reshape(1, -1)) / artifact.std.reshape(1, -1)

        hidden = np.zeros((1, artifact.hidden_size), dtype=np.float32)
        hidden_states = np.zeros((artifact.input_frames, artifact.hidden_size), dtype=np.float32)
        for step in range(artifact.input_frames):
            hidden = np.tanh(
                normalized[step : step + 1, :] @ artifact.input_weights
                + hidden @ artifact.hidden_weights
                + artifact.hidden_bias
            )
            hidden_states[step, :] = hidden[0]

        if artifact.temporal_summary_mode == "last_mean_max":
            summary = np.concatenate(
                [
                    hidden,
                    hidden_states.mean(axis=0, keepdims=True),
                    hidden_states.max(axis=0, keepdims=True),
                ],
                axis=1,
            )
        else:
            summary = hidden

        logits = summary @ artifact.output_weights + artifact.output_bias
        return logits[0]

    def _validate_request_preprocessing(self, request: RecognitionRequest) -> None:
        expected = self.artifact_info.preprocessing if self.artifact_info else None
        if not expected or request.preprocessing is None:
            return

        request_preprocessing = request.preprocessing
        mismatches = []
        if request_preprocessing.feature_contract_version != expected.get("feature_contract_version"):
            mismatches.append("feature_contract_version")
        if request_preprocessing.feature_dimension != expected.get("feature_dimension"):
            mismatches.append("feature_dimension")
        if request_preprocessing.normalization != expected.get("normalization"):
            mismatches.append("normalization")
        if request_preprocessing.sequence_resampling != expected.get("sequence_resampling"):
            mismatches.append("sequence_resampling")

        if mismatches:
            raise RequestCompatibilityError(
                "Request preprocessing does not match model artifact: "
                + ", ".join(mismatches)
                + "."
            )


def _collapse_logits(logits: np.ndarray) -> np.ndarray:
    if logits.ndim == 3:
        return logits[0].mean(axis=0)
    if logits.ndim == 2:
        return logits[0]
    if logits.ndim == 1:
        return logits
    raise RuntimeError(f"Unsupported model output rank: {logits.ndim}")


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exps = np.exp(shifted)
    total = np.sum(exps)
    if total == 0:
        return np.zeros_like(values)
    return exps / total


def _resample_feature_tensor(sequence: np.ndarray, target_frames: int) -> np.ndarray:
    current_frames = sequence.shape[0]
    if current_frames == target_frames:
        return sequence.astype(np.float32, copy=True)
    if current_frames == 1:
        return np.repeat(sequence, target_frames, axis=0).astype(np.float32, copy=False)

    indices = np.linspace(0, current_frames - 1, target_frames)
    lower = np.floor(indices).astype(int)
    upper = np.ceil(indices).astype(int)
    alpha = (indices - lower).reshape(-1, 1)
    resampled = sequence[lower] * (1.0 - alpha) + sequence[upper] * alpha
    return resampled.astype(np.float32, copy=False)


def load_labels(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
        if not isinstance(raw, list):
            raise ModelLoadError("JSON labels file must contain an array of strings.")
        return [str(item) for item in raw]
    return [line.strip() for line in text.splitlines() if line.strip()]


def validate_model_session(session, labels: list[str], top_k: int = 3) -> ModelArtifactInfo:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1:
        raise ModelLoadError("The recognition model must expose exactly one input.")
    if not outputs:
        raise ModelLoadError("The recognition model must expose at least one output.")

    input_meta = inputs[0]
    output_meta = outputs[0]
    input_shape = list(input_meta.shape)
    output_shape = list(output_meta.shape)

    if len(input_shape) != 3:
        raise ModelLoadError(f"Model input rank must be 3, got shape {input_shape}.")
    if len(output_shape) not in (1, 2, 3):
        raise ModelLoadError(
            f"Model output rank must be 1, 2, or 3, got shape {output_shape}."
        )

    class_count = _extract_static_class_count(output_shape)
    if class_count is not None and class_count != len(labels):
        raise ModelLoadError(
            f"Output class count {class_count} does not match label count {len(labels)}."
        )

    return ModelArtifactInfo(
        input_name=input_meta.name,
        input_shape=input_shape,
        output_name=output_meta.name,
        output_shape=output_shape,
        label_count=len(labels),
        top_k=max(1, top_k),
        model_format="onnx",
        preprocessing=None,
    )


def validate_json_rnn_export(
    payload: dict[str, Any], *, labels: list[str] | None = None, top_k: int = 3
) -> tuple[JsonRnnArtifact, ModelArtifactInfo]:
    if not isinstance(payload, dict):
        raise ModelLoadError("JSON model export must be an object.")
    model_type = str(payload.get("model_type", ""))
    if model_type != "temporal-rnn-classifier":
        raise ModelLoadError(
            f"Unsupported JSON model_type {model_type!r}; expected 'temporal-rnn-classifier'."
        )

    embedded_labels = payload.get("labels")
    if not isinstance(embedded_labels, list) or not embedded_labels:
        raise ModelLoadError("JSON model export must contain a non-empty 'labels' array.")
    embedded_labels = [str(item) for item in embedded_labels]
    if labels and labels != embedded_labels:
        raise ModelLoadError("External labels file does not match labels embedded in JSON model export.")

    feature_dimension = int(payload["feature_dimension"])
    input_frames = int(payload["input_frames"])
    hidden_size = int(payload["hidden_size"])
    temporal_summary_mode = str(payload.get("temporal_summary_mode", "last"))
    normalization = payload["normalization"]
    preprocessing = payload.get("preprocessing")
    weights = payload["weights"]

    if not isinstance(preprocessing, dict):
        raise ModelLoadError("JSON model export must contain a 'preprocessing' object.")
    required_preprocessing_fields = (
        "feature_contract_version",
        "feature_dimension",
        "normalization",
        "sequence_resampling",
        "source",
    )
    for field_name in required_preprocessing_fields:
        if field_name not in preprocessing:
            raise ModelLoadError(
                f"JSON model export preprocessing is missing required field {field_name!r}."
            )
    if int(preprocessing["feature_dimension"]) != feature_dimension:
        raise ModelLoadError(
            "JSON model export preprocessing.feature_dimension must match feature_dimension."
        )

    mean = _to_numpy_vector(normalization["mean"], "normalization.mean")
    std = _to_numpy_vector(normalization["std"], "normalization.std")
    if mean.shape[0] != feature_dimension or std.shape[0] != feature_dimension:
        raise ModelLoadError("Normalization vectors must match feature_dimension.")

    output_summary_size = _summary_size(hidden_size, temporal_summary_mode)
    input_weights = _to_numpy_matrix(
        weights["input_weights"], "weights.input_weights", (feature_dimension, hidden_size)
    )
    hidden_weights = _to_numpy_matrix(
        weights["hidden_weights"], "weights.hidden_weights", (hidden_size, hidden_size)
    )
    hidden_bias = _to_numpy_vector(weights["hidden_bias"], "weights.hidden_bias")
    output_weights = _to_numpy_matrix(
        weights["output_weights"], "weights.output_weights", (output_summary_size, len(embedded_labels))
    )
    output_bias = _to_numpy_vector(weights["output_bias"], "weights.output_bias")

    if hidden_bias.shape[0] != hidden_size:
        raise ModelLoadError("weights.hidden_bias length must match hidden_size.")
    if output_bias.shape[0] != len(embedded_labels):
        raise ModelLoadError("weights.output_bias length must match label count.")

    artifact = JsonRnnArtifact(
        feature_dimension=feature_dimension,
        hidden_bias=hidden_bias,
        hidden_size=hidden_size,
        hidden_weights=hidden_weights,
        input_frames=input_frames,
        input_weights=input_weights,
        labels=embedded_labels,
        mean=mean,
        output_bias=output_bias,
        output_weights=output_weights,
        preprocessing={
            "feature_contract_version": str(preprocessing["feature_contract_version"]),
            "feature_dimension": int(preprocessing["feature_dimension"]),
            "normalization": str(preprocessing["normalization"]),
            "sequence_resampling": str(preprocessing["sequence_resampling"]),
            "source": str(preprocessing["source"]),
        },
        std=std,
        temporal_summary_mode=temporal_summary_mode,
    )
    info = ModelArtifactInfo(
        input_name="features",
        input_shape=[1, input_frames, feature_dimension],
        output_name="logits",
        output_shape=[1, len(embedded_labels)],
        label_count=len(embedded_labels),
        top_k=max(1, top_k),
        model_format="json-rnn",
        preprocessing=artifact.preprocessing,
    )
    return artifact, info


def _summary_size(hidden_size: int, temporal_summary_mode: str) -> int:
    if temporal_summary_mode == "last":
        return hidden_size
    if temporal_summary_mode == "last_mean_max":
        return hidden_size * 3
    raise ModelLoadError(
        f"Unsupported temporal_summary_mode {temporal_summary_mode!r}."
    )


def _to_numpy_vector(raw: Any, field_name: str) -> np.ndarray:
    if not isinstance(raw, list):
        raise ModelLoadError(f"{field_name} must be a list.")
    try:
        vector = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(f"{field_name} must contain only numeric values.") from exc
    if vector.ndim != 1:
        raise ModelLoadError(f"{field_name} must be one-dimensional.")
    return vector


def _to_numpy_matrix(raw: Any, field_name: str, expected_shape: tuple[int, int]) -> np.ndarray:
    if not isinstance(raw, list):
        raise ModelLoadError(f"{field_name} must be a nested list.")
    try:
        matrix = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ModelLoadError(f"{field_name} must contain only numeric values.") from exc
    if matrix.shape != expected_shape:
        raise ModelLoadError(
            f"{field_name} must have shape {expected_shape}, got {matrix.shape}."
        )
    return matrix


def _extract_static_class_count(output_shape: list[Any]) -> int | None:
    if not output_shape:
        return None
    candidate = output_shape[-1]
    if isinstance(candidate, int):
        return candidate
    if isinstance(candidate, str):
        return None
    return None
