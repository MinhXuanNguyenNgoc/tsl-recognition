from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from training.common.io_utils import read_json, write_json
from training.config import create_default_config
from training.train.train_tsl_classifier import (
    _prepare_dataset,
    load_trained_artifact,
    predict_probabilities,
)


def _safe_divide(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _build_confusion_matrix(
    truth: np.ndarray,
    predictions: np.ndarray,
    class_count: int,
) -> np.ndarray:
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    for actual, predicted in zip(truth, predictions, strict=False):
        matrix[int(actual), int(predicted)] += 1
    return matrix


def _top_k_accuracy(probabilities: np.ndarray, labels: np.ndarray, top_k: int) -> float | None:
    if probabilities.shape[0] == 0:
        return None
    k = max(1, min(top_k, probabilities.shape[1]))
    top_indices = np.argsort(probabilities, axis=1)[:, -k:]
    hits = sum(int(label in row) for label, row in zip(labels, top_indices, strict=False))
    return hits / probabilities.shape[0]


def _split_report(
    *,
    labels: list[str],
    split_name: str,
    samples: np.ndarray,
    truth: np.ndarray,
    probabilities: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    if samples.shape[0] == 0:
        return {
            "confusion_matrix": [],
            "macro_f1": None,
            "per_class": [],
            "sample_count": 0,
            "top_1_accuracy": None,
            "top_k_accuracy": None,
        }

    predictions = probabilities.argmax(axis=1)
    confusion = _build_confusion_matrix(truth, predictions, len(labels))
    per_class = []
    f1_scores = []
    for label_index, label in enumerate(labels):
        true_positive = int(confusion[label_index, label_index])
        false_positive = int(confusion[:, label_index].sum() - true_positive)
        false_negative = int(confusion[label_index, :].sum() - true_positive)
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        f1_scores.append(f1)
        per_class.append(
            {
                "f1": f1,
                "label": label,
                "precision": precision,
                "recall": recall,
                "support": int(confusion[label_index, :].sum()),
            }
        )

    return {
        "confusion_matrix": confusion.tolist(),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class": per_class,
        "sample_count": int(samples.shape[0]),
        "split": split_name,
        "top_1_accuracy": float(np.mean(predictions == truth)),
        "top_k_accuracy": _top_k_accuracy(probabilities, truth, top_k),
    }


def evaluate_artifact(
    model_path: Path | None = None,
    config=None,
) -> dict[str, Any]:
    config = config or create_default_config()
    model_path = model_path or (config.paths.model_output_dir / "model_artifact.json")
    if not model_path.exists():
        raise FileNotFoundError(f"Training artifact not found: {model_path}")
    if not config.paths.feature_dataset.exists():
        raise FileNotFoundError(f"Feature dataset not found: {config.paths.feature_dataset}")

    artifact = load_trained_artifact(model_path)
    dataset = read_json(config.paths.feature_dataset)
    prepared_splits, labels = _prepare_dataset(dataset, config)
    if labels != artifact.labels:
        raise ValueError("Feature dataset labels do not match the trained artifact labels.")

    report = {
        "feature_dimension": artifact.feature_dimension,
        "input_frames": artifact.input_frames,
        "labels": labels,
        "model_type": artifact.model_type,
        "splits": {},
        "top_k": config.top_k,
    }
    for split_name, split in prepared_splits.items():
        if split.sample_count:
            probabilities = predict_probabilities(split.samples, artifact)
        else:
            probabilities = np.zeros((0, len(labels)), dtype=np.float64)
        report["splits"][split_name] = _split_report(
            labels=labels,
            split_name=split_name,
            samples=split.samples,
            truth=split.labels,
            probabilities=probabilities,
            top_k=config.top_k,
        )

    return report


def main() -> int:
    config = create_default_config()
    try:
        report = evaluate_artifact(config=config)
    except (FileNotFoundError, ValueError, KeyError, TypeError) as error:
        print(error)
        print("Run training/preprocess/build_feature_dataset.py and training/train/train_tsl_classifier.py first.")
        return 1

    report_path = config.paths.model_output_dir / "evaluation_report.json"
    write_json(report_path, report)

    print("Evaluation summary")
    print(f"Model type: {report['model_type']}")
    print(f"Feature dimension: {report['feature_dimension']}")
    print(f"Input frames: {report['input_frames']}")
    print(f"Label count: {len(report['labels'])}")
    for split_name, split_report in report["splits"].items():
        top_1 = split_report["top_1_accuracy"]
        macro_f1 = split_report["macro_f1"]
        top_k = split_report["top_k_accuracy"]
        print(
            f"{split_name}: samples={split_report['sample_count']} "
            f"top1={'n/a' if top_1 is None else f'{top_1:.3f}'} "
            f"top{report['top_k']}={'n/a' if top_k is None else f'{top_k:.3f}'} "
            f"macro_f1={'n/a' if macro_f1 is None else f'{macro_f1:.3f}'}"
        )
    print(f"Wrote evaluation report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
