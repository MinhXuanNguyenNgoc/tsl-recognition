from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from training.common.io_utils import read_json, write_json
from training.common.schemas import DatasetSchemaError, FeatureWindow, RawSample
from training.config import create_default_config


def _slugify(value: str) -> str:
    lowered = value.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug or "sample"


def _parse_segment_labels(items: list[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"Invalid segment label {item!r}. Expected format segment-id=GLOSS."
            )
        segment_id, gloss = item.split("=", 1)
        segment_id = segment_id.strip()
        gloss = gloss.strip()
        if not segment_id or not gloss:
            raise ValueError(
                f"Invalid segment label {item!r}. Both segment id and gloss are required."
            )
        labels[segment_id] = gloss
    return labels


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if manifest_path.exists():
        payload = read_json(manifest_path)
        payload.setdefault("samples", [])
        return payload
    return {"samples": []}


def _store_manifest_sample(
    manifest_payload: dict[str, Any],
    sample: RawSample,
) -> None:
    samples: list[dict[str, Any]] = manifest_payload["samples"]
    for index, existing in enumerate(samples):
        if str(existing.get("sample_id")) == sample.sample_id:
            samples[index] = {
                "sample_id": sample.sample_id,
                "signer_id": sample.signer_id,
                "gloss": sample.gloss,
                "source": sample.source,
                "split": sample.split,
            }
            return
    samples.append(
        {
            "sample_id": sample.sample_id,
            "signer_id": sample.signer_id,
            "gloss": sample.gloss,
            "source": sample.source,
            "split": sample.split,
        }
    )


def _relative_source_path(output_path: Path, manifest_path: Path) -> str:
    return output_path.resolve().relative_to(manifest_path.parent.resolve()).as_posix()


def _copy_metadata(payload: dict[str, Any], export_kind: str) -> dict[str, Any]:
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        metadata = dict(metadata)
    else:
        metadata = {}
    metadata["exportKind"] = export_kind
    return metadata


def _build_segment_artifact(
    payload: dict[str, Any],
    segment_id: str,
    frames: list[dict[str, Any]],
    gloss: str,
    signer_id: str,
) -> dict[str, Any]:
    window = FeatureWindow.from_feature_frames(frames)
    return {
        "metadata": {
            **_copy_metadata(payload, "labeled_segment"),
            "gloss": gloss,
            "segmentId": segment_id,
            "signerId": signer_id,
        },
        "sessionId": payload.get("recognition", {}).get("sessionId")
        or payload.get("metadata", {}).get("sessionId"),
        "segmentId": segment_id,
        "startTimestampMs": window.start_timestamp_ms,
        "endTimestampMs": window.end_timestamp_ms,
        "feature_frames": frames,
        "features": {
            "frames": window.frames,
            "dimension": window.dimension,
            "data": window.data,
        },
    }


def _build_window_artifact(
    payload: dict[str, Any],
    gloss: str,
    signer_id: str,
) -> dict[str, Any]:
    window = FeatureWindow.from_payload(payload)
    return {
        "metadata": {
            **_copy_metadata(payload, "labeled_window"),
            "gloss": gloss,
            "signerId": signer_id,
        },
        "startTimestampMs": window.start_timestamp_ms,
        "endTimestampMs": window.end_timestamp_ms,
        "frames": window.frames,
        "dimension": window.dimension,
        "data": window.data,
    }


def _write_sample(
    *,
    artifact: dict[str, Any],
    gloss: str,
    signer_id: str,
    split: str,
    output_dir: Path,
    manifest_path: Path,
    sample_suffix: str,
    manifest_payload: dict[str, Any],
) -> RawSample:
    sample_id = f"{_slugify(signer_id)}-{sample_suffix}-{_slugify(gloss)}"
    sample_path = output_dir / signer_id / f"{sample_id}.json"
    write_json(sample_path, artifact)
    sample = RawSample(
        sample_id=sample_id,
        signer_id=signer_id,
        gloss=gloss,
        source=_relative_source_path(sample_path, manifest_path),
        split=split,
    )
    _store_manifest_sample(manifest_payload, sample)
    return sample


def label_exported_artifact(
    *,
    input_path: Path,
    signer_id: str,
    split: str,
    gloss: str | None,
    segment_labels: dict[str, str],
    manifest_path: Path,
    output_dir: Path,
) -> list[RawSample]:
    payload = read_json(input_path)
    manifest_payload = _load_manifest(manifest_path)
    created_samples: list[RawSample] = []

    feature_frames = payload.get("feature_frames")
    if isinstance(feature_frames, list) and any(
        isinstance(frame, dict) and frame.get("segmentId") for frame in feature_frames
    ):
        frames_by_segment: dict[str, list[dict[str, Any]]] = {}
        for frame in feature_frames:
            if not isinstance(frame, dict):
                continue
            segment_id = frame.get("segmentId")
            if not segment_id:
                continue
            frames_by_segment.setdefault(str(segment_id), []).append(frame)

        if not frames_by_segment:
            raise DatasetSchemaError("No labeled segments were found in feature_frames.")
        if not segment_labels:
            known_segments = ", ".join(sorted(frames_by_segment))
            raise DatasetSchemaError(
                "Session artifact contains multiple segments. Provide --segment-label "
                f"entries for one or more segment ids: {known_segments}"
            )

        for segment_id, segment_gloss in segment_labels.items():
            segment_frames = frames_by_segment.get(segment_id)
            if not segment_frames:
                raise DatasetSchemaError(
                    f"Segment {segment_id!r} was not found in {input_path.name}."
                )
            artifact = _build_segment_artifact(
                payload,
                segment_id=segment_id,
                frames=segment_frames,
                gloss=segment_gloss,
                signer_id=signer_id,
            )
            created_samples.append(
                _write_sample(
                    artifact=artifact,
                    gloss=segment_gloss,
                    signer_id=signer_id,
                    split=split,
                    output_dir=output_dir,
                    manifest_path=manifest_path,
                    sample_suffix=f"{input_path.stem}-{_slugify(segment_id)}",
                    manifest_payload=manifest_payload,
                )
            )
    else:
        if not gloss:
            raise DatasetSchemaError(
                "A non-session artifact requires --gloss so it can be added to the manifest."
            )
        artifact = _build_window_artifact(payload, gloss=gloss, signer_id=signer_id)
        created_samples.append(
            _write_sample(
                artifact=artifact,
                gloss=gloss,
                signer_id=signer_id,
                split=split,
                output_dir=output_dir,
                manifest_path=manifest_path,
                sample_suffix=input_path.stem,
                manifest_payload=manifest_payload,
            )
        )

    write_json(manifest_path, manifest_payload)
    return created_samples


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Label exported holistic-live session or feature-window artifacts."
    )
    parser.add_argument("--input", required=True, help="Path to the exported JSON artifact.")
    parser.add_argument("--signer-id", required=True, help="Signer identifier.")
    parser.add_argument(
        "--split",
        default="train",
        choices=("train", "val", "test"),
        help="Dataset split for created samples.",
    )
    parser.add_argument(
        "--gloss",
        help="Gloss label for single-window artifacts or whole-session exports with one target.",
    )
    parser.add_argument(
        "--segment-label",
        action="append",
        default=[],
        help="Per-segment label mapping in the form segment-id=GLOSS. Repeat for multiple segments.",
    )
    parser.add_argument(
        "--manifest",
        help="Path to training manifest. Defaults to training/datasets/manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for labeled sample artifacts. Defaults to training/datasets/captures.",
    )
    return parser


def main() -> int:
    config = create_default_config()
    parser = _create_parser()
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve() if args.manifest else config.paths.dataset_manifest
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (config.paths.dataset_manifest.parent / "captures").resolve()
    )

    try:
        created_samples = label_exported_artifact(
            input_path=Path(args.input).resolve(),
            signer_id=args.signer_id,
            split=args.split,
            gloss=args.gloss,
            segment_labels=_parse_segment_labels(args.segment_label),
            manifest_path=manifest_path,
            output_dir=output_dir,
        )
    except (DatasetSchemaError, FileNotFoundError, ValueError, KeyError, TypeError) as error:
        print(error)
        return 1

    for sample in created_samples:
        print(
            f"Labeled {sample.sample_id} -> {sample.gloss} "
            f"({sample.split}) at {sample.source}"
        )
    print(f"Updated manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
