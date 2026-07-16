from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DatasetSchemaError(ValueError):
    """Raised when a training dataset artifact has an invalid shape."""


@dataclass(slots=True)
class RawSample:
    sample_id: str
    signer_id: str
    gloss: str
    source: str
    split: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RawSample":
        return cls(
            sample_id=str(payload["sample_id"]),
            signer_id=str(payload["signer_id"]),
            gloss=str(payload["gloss"]),
            source=str(payload["source"]),
            split=str(payload["split"]),
        )

    def resolve_source_path(self, manifest_dir: Path) -> Path:
        source_path = Path(self.source)
        if source_path.is_absolute():
            return source_path
        return (manifest_dir / source_path).resolve()


@dataclass(slots=True)
class FeatureSample:
    sample_id: str
    signer_id: str
    gloss: str
    label_index: int
    split: str
    frames: int
    dimension: int
    data: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": self.data,
            "dimension": self.dimension,
            "frames": self.frames,
            "gloss": self.gloss,
            "label_index": self.label_index,
            "sample_id": self.sample_id,
            "signer_id": self.signer_id,
            "split": self.split,
        }


@dataclass(slots=True)
class FeatureWindow:
    frames: int
    dimension: int
    data: list[float]
    start_timestamp_ms: int = 0
    end_timestamp_ms: int = 0

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "FeatureWindow":
        if "features" in payload and isinstance(payload["features"], dict):
            base = payload["features"]
            start_timestamp_ms = _coerce_int(payload.get("startTimestampMs", 0))
            end_timestamp_ms = _coerce_int(payload.get("endTimestampMs", 0))
            return cls.from_flat_export(
                base,
                start_timestamp_ms=start_timestamp_ms,
                end_timestamp_ms=end_timestamp_ms,
            )

        if "feature_window" in payload and isinstance(payload["feature_window"], dict):
            return cls.from_payload(payload["feature_window"])

        if "feature_frames" in payload and isinstance(payload["feature_frames"], list):
            return cls.from_feature_frames(payload["feature_frames"])

        if all(key in payload for key in ("frames", "dimension", "data")):
            return cls.from_flat_export(payload)

        raise DatasetSchemaError(
            "Expected one of: {frames, dimension, data}, {features: ...}, "
            "or {feature_frames: [...]}."
        )

    @classmethod
    def from_flat_export(
        cls,
        payload: dict[str, Any],
        *,
        start_timestamp_ms: int | None = None,
        end_timestamp_ms: int | None = None,
    ) -> "FeatureWindow":
        frames = _coerce_positive_int(payload.get("frames"), "frames")
        dimension = _coerce_positive_int(payload.get("dimension"), "dimension")
        data = _coerce_float_list(payload.get("data"), "data")
        if len(data) != frames * dimension:
            raise DatasetSchemaError(
                f"Feature data length {len(data)} does not match frames * dimension "
                f"({frames} * {dimension})."
            )
        return cls(
            frames=frames,
            dimension=dimension,
            data=data,
            start_timestamp_ms=_coerce_int(
                payload.get("startTimestampMs", start_timestamp_ms or 0)
            ),
            end_timestamp_ms=_coerce_int(
                payload.get("endTimestampMs", end_timestamp_ms or 0)
            ),
        )

    @classmethod
    def from_feature_frames(cls, frames_payload: list[Any]) -> "FeatureWindow":
        if not frames_payload:
            raise DatasetSchemaError("feature_frames must contain at least one frame.")

        vectors: list[list[float]] = []
        dimension: int | None = None
        start_timestamp_ms = 0
        end_timestamp_ms = 0

        for index, frame in enumerate(frames_payload):
            if not isinstance(frame, dict):
                raise DatasetSchemaError(f"feature_frames[{index}] must be an object.")
            vector = _coerce_float_list(frame.get("vector"), f"feature_frames[{index}].vector")
            frame_dimension = _coerce_positive_int(
                frame.get("dimension", len(vector)),
                f"feature_frames[{index}].dimension",
            )
            if len(vector) != frame_dimension:
                raise DatasetSchemaError(
                    f"feature_frames[{index}].vector length {len(vector)} does not match "
                    f"dimension {frame_dimension}."
                )
            if dimension is None:
                dimension = frame_dimension
                start_timestamp_ms = _coerce_int(frame.get("timestampMs", 0))
            elif frame_dimension != dimension:
                raise DatasetSchemaError(
                    "All feature frame vectors must share the same dimension."
                )
            end_timestamp_ms = _coerce_int(frame.get("timestampMs", end_timestamp_ms))
            vectors.append(vector)

        flattened = [value for vector in vectors for value in vector]
        return cls(
            frames=len(vectors),
            dimension=dimension or 0,
            data=flattened,
            start_timestamp_ms=start_timestamp_ms,
            end_timestamp_ms=end_timestamp_ms,
        )


def _coerce_positive_int(value: Any, field_name: str) -> int:
    coerced = _coerce_int(value)
    if coerced <= 0:
        raise DatasetSchemaError(f"{field_name} must be a positive integer.")
    return coerced


def _coerce_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise DatasetSchemaError(f"Expected integer value, got {value!r}.") from error


def _coerce_float_list(value: Any, field_name: str) -> list[float]:
    if not isinstance(value, list):
        raise DatasetSchemaError(f"{field_name} must be a list.")
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError) as error:
        raise DatasetSchemaError(f"{field_name} must contain only numeric values.") from error
