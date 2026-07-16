from __future__ import annotations

from training.common.io_utils import read_json, write_json, write_text
from training.common.schemas import DatasetSchemaError, FeatureSample, FeatureWindow, RawSample
from training.config import TrainingConfig, create_default_config


def _chunk_feature_rows(data: list[float], dimension: int) -> list[list[float]]:
    return [data[index:index + dimension] for index in range(0, len(data), dimension)]


def _flatten_rows(rows: list[list[float]]) -> list[float]:
    return [value for row in rows for value in row]


def _resize_feature_rows(
    rows: list[list[float]],
    *,
    min_frames: int,
    max_frames: int,
) -> list[list[float]]:
    if not rows:
        raise DatasetSchemaError("Feature window contains no frame rows.")

    if len(rows) > max_frames:
        if max_frames == 1:
            return [rows[-1]]
        selected = []
        last_index = len(rows) - 1
        for output_index in range(max_frames):
            source_index = round(output_index * last_index / (max_frames - 1))
            selected.append(rows[source_index])
        rows = selected

    if len(rows) < min_frames:
        pad_row = rows[-1]
        rows = rows + [pad_row[:] for _ in range(min_frames - len(rows))]

    return rows


def _load_feature_window(sample: RawSample, config: TrainingConfig) -> FeatureWindow:
    source_path = sample.resolve_source_path(config.paths.dataset_manifest.parent)
    if not source_path.exists():
        raise FileNotFoundError(f"Sample source not found: {source_path}")

    payload = read_json(source_path)
    window = FeatureWindow.from_payload(payload)
    if window.dimension != config.feature_dimension:
        raise DatasetSchemaError(
            f"Sample {sample.sample_id} has feature dimension {window.dimension}, "
            f"expected {config.feature_dimension}."
        )
    return window


def build_feature_dataset(config: TrainingConfig | None = None) -> dict[str, object]:
    config = config or create_default_config()
    manifest_path = config.paths.dataset_manifest
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    manifest = read_json(manifest_path)
    samples = [RawSample.from_dict(item) for item in manifest.get("samples", [])]
    if not samples:
        raise DatasetSchemaError("Dataset manifest contains no samples.")

    labels = sorted({sample.gloss for sample in samples})
    label_to_index = {label: index for index, label in enumerate(labels)}

    feature_samples = []
    for sample in samples:
        window = _load_feature_window(sample, config)
        rows = _chunk_feature_rows(window.data, window.dimension)
        resized_rows = _resize_feature_rows(
            rows,
            min_frames=config.min_frames,
            max_frames=config.max_frames,
        )
        feature_samples.append(
            FeatureSample(
                sample_id=sample.sample_id,
                signer_id=sample.signer_id,
                gloss=sample.gloss,
                label_index=label_to_index[sample.gloss],
                split=sample.split,
                frames=len(resized_rows),
                dimension=config.feature_dimension,
                data=_flatten_rows(resized_rows),
            )
        )

    return {
        "feature_dimension": config.feature_dimension,
        "labels": labels,
        "samples": [sample.to_dict() for sample in feature_samples],
    }


def main() -> int:
    config = create_default_config()
    try:
        dataset_payload = build_feature_dataset(config)
    except (DatasetSchemaError, FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(error)
        return 1

    write_json(config.paths.feature_dataset, dataset_payload)
    write_text(config.paths.labels_path, "\n".join(dataset_payload["labels"]) + "\n")

    print(f"Wrote feature dataset: {config.paths.feature_dataset}")
    print(f"Wrote labels file: {config.paths.labels_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
