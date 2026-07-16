from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class SchemaError(ValueError):
    """Raised when a request or response payload does not match the schema."""


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaError(f"Field '{field_name}' must be an object.")
    return value


def _require_list(value: Any, field_name: str) -> list[Any]:
    if not isinstance(value, list):
        raise SchemaError(f"Field '{field_name}' must be a list.")
    return value


def _coerce_float(value: Any, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"Field '{field_name}' must be a number.") from exc


def _coerce_int(value: Any, field_name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"Field '{field_name}' must be an integer.") from exc


def _coerce_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise SchemaError(f"Field '{field_name}' must be a boolean.")


def _coerce_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise SchemaError(f"Field '{field_name}' must be a string.")
    return value


@dataclass(slots=True)
class FeatureWindow:
    frames: int
    dimension: int
    data: list[float]

    @classmethod
    def from_dict(cls, payload: Any) -> "FeatureWindow":
        data = _require_mapping(payload, "features")
        frames = _coerce_int(data.get("frames"), "features.frames")
        dimension = _coerce_int(data.get("dimension"), "features.dimension")
        raw_values = _require_list(data.get("data"), "features.data")
        flattened = [
            _coerce_float(item, f"features.data[{index}]")
            for index, item in enumerate(raw_values)
        ]
        expected_values = frames * dimension
        if expected_values and len(flattened) != expected_values:
            raise SchemaError(
                "Field 'features.data' length does not match frames * dimension."
            )
        return cls(frames=frames, dimension=dimension, data=flattened)

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": self.data,
            "dimension": self.dimension,
            "frames": self.frames,
        }


@dataclass(slots=True)
class QualitySummary:
    face_visible_ratio: float
    left_hand_visible_ratio: float
    right_hand_visible_ratio: float

    @classmethod
    def from_dict(cls, payload: Any) -> "QualitySummary":
        data = _require_mapping(payload, "quality")
        return cls(
            face_visible_ratio=_coerce_float(
                data.get("faceVisibleRatio"), "quality.faceVisibleRatio"
            ),
            left_hand_visible_ratio=_coerce_float(
                data.get("leftHandVisibleRatio"), "quality.leftHandVisibleRatio"
            ),
            right_hand_visible_ratio=_coerce_float(
                data.get("rightHandVisibleRatio"), "quality.rightHandVisibleRatio"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "faceVisibleRatio": self.face_visible_ratio,
            "leftHandVisibleRatio": self.left_hand_visible_ratio,
            "rightHandVisibleRatio": self.right_hand_visible_ratio,
        }


@dataclass(slots=True)
class PreprocessingSummary:
    feature_contract_version: str
    feature_dimension: int
    normalization: str
    sequence_resampling: str
    source: str

    @classmethod
    def from_dict(cls, payload: Any) -> "PreprocessingSummary":
        data = _require_mapping(payload, "preprocessing")
        return cls(
            feature_contract_version=_coerce_string(
                data.get("featureContractVersion"), "preprocessing.featureContractVersion"
            ),
            feature_dimension=_coerce_int(
                data.get("featureDimension"), "preprocessing.featureDimension"
            ),
            normalization=_coerce_string(
                data.get("normalization"), "preprocessing.normalization"
            ),
            sequence_resampling=_coerce_string(
                data.get("sequenceResampling"), "preprocessing.sequenceResampling"
            ),
            source=_coerce_string(data.get("source"), "preprocessing.source"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "featureContractVersion": self.feature_contract_version,
            "featureDimension": self.feature_dimension,
            "normalization": self.normalization,
            "sequenceResampling": self.sequence_resampling,
            "source": self.source,
        }


@dataclass(slots=True)
class RecognitionRequest:
    session_id: str
    segment_id: str
    start_timestamp_ms: float
    end_timestamp_ms: float
    fps: float
    partial: bool
    features: FeatureWindow
    quality: QualitySummary
    preprocessing: PreprocessingSummary | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> "RecognitionRequest":
        data = _require_mapping(payload, "request")
        return cls(
            session_id=_coerce_string(data.get("sessionId"), "sessionId"),
            segment_id=_coerce_string(data.get("segmentId"), "segmentId"),
            start_timestamp_ms=_coerce_float(
                data.get("startTimestampMs"), "startTimestampMs"
            ),
            end_timestamp_ms=_coerce_float(
                data.get("endTimestampMs"), "endTimestampMs"
            ),
            fps=_coerce_float(data.get("fps"), "fps"),
            partial=_coerce_bool(data.get("partial"), "partial"),
            features=FeatureWindow.from_dict(data.get("features")),
            quality=QualitySummary.from_dict(data.get("quality")),
            preprocessing=(
                PreprocessingSummary.from_dict(data.get("preprocessing"))
                if data.get("preprocessing") is not None
                else None
            ),
        )


@dataclass(slots=True)
class GlossToken:
    token: str
    score: float

    @classmethod
    def from_dict(cls, payload: Any) -> "GlossToken":
        data = _require_mapping(payload, "gloss_token")
        return cls(
            token=_coerce_string(data.get("token"), "gloss_token.token"),
            score=_coerce_float(data.get("score"), "gloss_token.score"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "token": self.token,
        }


@dataclass(slots=True)
class RecognitionAlternative:
    text: str
    confidence: float

    @classmethod
    def from_dict(cls, payload: Any) -> "RecognitionAlternative":
        data = _require_mapping(payload, "alternative")
        return cls(
            text=_coerce_string(data.get("text"), "alternative.text"),
            confidence=_coerce_float(
                data.get("confidence"), "alternative.confidence"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "text": self.text,
        }


@dataclass(slots=True)
class RecognitionResponse:
    segment_id: str
    partial: bool
    text: str
    draft_text: str
    gloss_text: str
    decoder_mode: str
    confidence: float
    gloss_tokens: list[GlossToken] = field(default_factory=list)
    alternatives: list[RecognitionAlternative] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alternatives": [item.to_dict() for item in self.alternatives],
            "confidence": self.confidence,
            "decoder_mode": self.decoder_mode,
            "draft_text": self.draft_text,
            "gloss_text": self.gloss_text,
            "gloss_tokens": [item.to_dict() for item in self.gloss_tokens],
            "partial": self.partial,
            "segment_id": self.segment_id,
            "text": self.text,
        }
