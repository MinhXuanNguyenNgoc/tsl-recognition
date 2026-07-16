from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from training.common.io_utils import read_json, write_json
from training.config import TrainingConfig, create_default_config


@dataclass(slots=True)
class PreparedSplit:
    labels: np.ndarray
    samples: np.ndarray
    sample_count: int


@dataclass(slots=True)
class TrainedRnnArtifact:
    feature_dimension: int
    hidden_size: int
    input_frames: int
    labels: list[str]
    mean: np.ndarray
    model_type: str
    output_bias: np.ndarray
    output_weights: np.ndarray
    hidden_bias: np.ndarray
    hidden_weights: np.ndarray
    input_weights: np.ndarray
    std: np.ndarray
    temporal_summary_mode: str


def _reshape_sample(sample: dict[str, Any], feature_dimension: int) -> np.ndarray:
    frames = int(sample["frames"])
    data = np.asarray(sample["data"], dtype=np.float64)
    return data.reshape(frames, feature_dimension)


def _resample_rows(rows: np.ndarray, target_frames: int) -> np.ndarray:
    if rows.shape[0] == target_frames:
        return rows.copy()
    if rows.shape[0] == 1:
        return np.repeat(rows, target_frames, axis=0)

    indices = np.linspace(0, rows.shape[0] - 1, target_frames)
    lower = np.floor(indices).astype(int)
    upper = np.ceil(indices).astype(int)
    alpha = (indices - lower).reshape(-1, 1)
    return rows[lower] * (1.0 - alpha) + rows[upper] * alpha


def _prepare_dataset(
    dataset: dict[str, Any],
    config: TrainingConfig,
) -> tuple[dict[str, PreparedSplit], list[str]]:
    labels = [str(label) for label in dataset["labels"]]
    feature_dimension = int(dataset["feature_dimension"])
    samples = dataset["samples"]

    split_sequences: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_labels: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    for sample in samples:
        split = str(sample["split"])
        if split not in split_sequences:
            continue
        rows = _reshape_sample(sample, feature_dimension)
        resized = _resample_rows(rows, config.max_frames)
        split_sequences[split].append(resized)
        split_labels[split].append(int(sample["label_index"]))

    prepared: dict[str, PreparedSplit] = {}
    for split in ("train", "val", "test"):
        if split_sequences[split]:
            sample_array = np.stack(split_sequences[split]).astype(np.float64)
            label_array = np.asarray(split_labels[split], dtype=np.int64)
        else:
            sample_array = np.zeros(
                (0, config.max_frames, feature_dimension), dtype=np.float64
            )
            label_array = np.zeros((0,), dtype=np.int64)
        prepared[split] = PreparedSplit(
            labels=label_array,
            samples=sample_array,
            sample_count=sample_array.shape[0],
        )

    return prepared, labels


def _normalize_splits(splits: dict[str, PreparedSplit]) -> tuple[np.ndarray, np.ndarray]:
    train_samples = splits["train"].samples
    mean = train_samples.mean(axis=(0, 1))
    std = train_samples.std(axis=(0, 1))
    std = np.where(std < 1e-6, 1.0, std)

    for split in splits.values():
        if split.sample_count:
            split.samples[:] = (split.samples - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)

    return mean, std


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def load_trained_artifact(path: Path) -> TrainedRnnArtifact:
    payload = read_json(path)
    if payload.get("model_type") != "temporal-rnn-classifier":
        raise ValueError(
            f"Unsupported model_type {payload.get('model_type')!r}; expected 'temporal-rnn-classifier'."
        )
    weights = payload["weights"]
    normalization = payload["normalization"]
    labels = [str(label) for label in payload["labels"]]
    return TrainedRnnArtifact(
        feature_dimension=int(payload["feature_dimension"]),
        hidden_size=int(payload["hidden_size"]),
        input_frames=int(payload["input_frames"]),
        labels=labels,
        mean=np.asarray(normalization["mean"], dtype=np.float64),
        model_type=str(payload["model_type"]),
        output_bias=np.asarray(weights["output_bias"], dtype=np.float64),
        output_weights=np.asarray(weights["output_weights"], dtype=np.float64),
        hidden_bias=np.asarray(weights["hidden_bias"], dtype=np.float64),
        hidden_weights=np.asarray(weights["hidden_weights"], dtype=np.float64),
        input_weights=np.asarray(weights["input_weights"], dtype=np.float64),
        std=np.asarray(normalization["std"], dtype=np.float64),
        temporal_summary_mode=str(payload.get("temporal_summary_mode", "last")),
    )


def _build_temporal_summary(
    hidden_states: np.ndarray,
    temporal_summary_mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if temporal_summary_mode == "last":
        return hidden_states[:, -1, :], {"mode": "last"}
    if temporal_summary_mode == "last_mean_max":
        last_summary = hidden_states[:, -1, :]
        mean_summary = hidden_states.mean(axis=1)
        max_indices = hidden_states.argmax(axis=1)
        max_summary = hidden_states.max(axis=1)
        summary = np.concatenate([last_summary, mean_summary, max_summary], axis=1)
        return summary, {"mode": temporal_summary_mode, "max_indices": max_indices}
    raise ValueError(f"Unsupported temporal_summary_mode {temporal_summary_mode!r}.")


def _forward_rnn(
    batch: np.ndarray,
    *,
    input_weights: np.ndarray,
    hidden_weights: np.ndarray,
    hidden_bias: np.ndarray,
    output_weights: np.ndarray,
    output_bias: np.ndarray,
    temporal_summary_mode: str = "last",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    batch_size, time_steps, _ = batch.shape
    hidden_size = hidden_bias.shape[0]
    hidden_states = np.zeros((batch_size, time_steps, hidden_size), dtype=np.float64)
    hidden = np.zeros((batch_size, hidden_size), dtype=np.float64)

    for step in range(time_steps):
        hidden = np.tanh(batch[:, step, :] @ input_weights + hidden @ hidden_weights + hidden_bias)
        hidden_states[:, step, :] = hidden

    summary, summary_aux = _build_temporal_summary(hidden_states, temporal_summary_mode)
    logits = summary @ output_weights + output_bias
    return hidden_states, summary, logits, summary_aux


def predict_probabilities(
    samples: np.ndarray,
    artifact: TrainedRnnArtifact,
) -> np.ndarray:
    if samples.shape[2] != artifact.feature_dimension:
        raise ValueError(
            f"Feature dimension mismatch: got {samples.shape[2]}, expected {artifact.feature_dimension}."
        )
    normalized = (
        samples - artifact.mean.reshape(1, 1, -1)
    ) / artifact.std.reshape(1, 1, -1)
    _, _, logits, _ = _forward_rnn(
        normalized,
        input_weights=artifact.input_weights,
        hidden_weights=artifact.hidden_weights,
        hidden_bias=artifact.hidden_bias,
        output_weights=artifact.output_weights,
        output_bias=artifact.output_bias,
        temporal_summary_mode=artifact.temporal_summary_mode,
    )
    return _softmax(logits)


def _train_rnn_classifier(
    train_samples: np.ndarray,
    train_labels: np.ndarray,
    *,
    class_count: int,
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    l2: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feature_count = train_samples.shape[2]

    input_weights = rng.normal(0.0, 0.08, size=(feature_count, hidden_size))
    hidden_weights = rng.normal(0.0, 0.08, size=(hidden_size, hidden_size))
    hidden_bias = np.zeros(hidden_size, dtype=np.float64)
    output_weights = rng.normal(0.0, 0.08, size=(hidden_size * 3, class_count))
    output_bias = np.zeros(class_count, dtype=np.float64)

    targets = np.eye(class_count, dtype=np.float64)[train_labels]
    batch_size, time_steps, _ = train_samples.shape

    for _ in range(epochs):
        hidden_states, summary, logits, summary_aux = _forward_rnn(
            train_samples,
            input_weights=input_weights,
            hidden_weights=hidden_weights,
            hidden_bias=hidden_bias,
            output_weights=output_weights,
            output_bias=output_bias,
            temporal_summary_mode="last_mean_max",
        )
        probabilities = _softmax(logits)
        output_errors = (probabilities - targets) / batch_size

        gradient_output_weights = summary.T @ output_errors + l2 * output_weights
        gradient_output_bias = output_errors.sum(axis=0)

        gradient_input_weights = np.zeros_like(input_weights)
        gradient_hidden_weights = np.zeros_like(hidden_weights)
        gradient_hidden_bias = np.zeros_like(hidden_bias)
        summary_gradient = output_errors @ output_weights.T
        hidden_gradient_by_step = np.zeros_like(hidden_states)
        hidden_size = hidden_bias.shape[0]

        last_gradient = summary_gradient[:, :hidden_size]
        mean_gradient = summary_gradient[:, hidden_size:hidden_size * 2] / time_steps
        max_gradient = summary_gradient[:, hidden_size * 2:]
        hidden_gradient_by_step[:, -1, :] += last_gradient
        hidden_gradient_by_step += mean_gradient[:, None, :]
        max_indices = summary_aux["max_indices"]
        for sample_index in range(batch_size):
            for hidden_index in range(hidden_size):
                hidden_gradient_by_step[
                    sample_index,
                    int(max_indices[sample_index, hidden_index]),
                    hidden_index,
                ] += max_gradient[sample_index, hidden_index]

        next_hidden_gradient = np.zeros((batch_size, hidden_size), dtype=np.float64)

        for step in range(time_steps - 1, -1, -1):
            hidden = hidden_states[:, step, :]
            previous_hidden = (
                hidden_states[:, step - 1, :]
                if step > 0
                else np.zeros((batch_size, hidden_size), dtype=np.float64)
            )
            total_hidden_gradient = next_hidden_gradient + hidden_gradient_by_step[:, step, :]
            tanh_gradient = total_hidden_gradient * (1.0 - hidden * hidden)

            gradient_hidden_bias += tanh_gradient.sum(axis=0)
            gradient_input_weights += train_samples[:, step, :].T @ tanh_gradient
            gradient_hidden_weights += previous_hidden.T @ tanh_gradient

            next_hidden_gradient = tanh_gradient @ hidden_weights.T

        gradient_input_weights += l2 * input_weights
        gradient_hidden_weights += l2 * hidden_weights

        input_weights -= learning_rate * gradient_input_weights
        hidden_weights -= learning_rate * gradient_hidden_weights
        hidden_bias -= learning_rate * gradient_hidden_bias
        output_weights -= learning_rate * gradient_output_weights
        output_bias -= learning_rate * gradient_output_bias

    return {
        "input_weights": input_weights,
        "hidden_weights": hidden_weights,
        "hidden_bias": hidden_bias,
        "output_weights": output_weights,
        "output_bias": output_bias,
    }


def _evaluate_split(
    samples: np.ndarray,
    labels: np.ndarray,
    *,
    model: dict[str, np.ndarray],
) -> dict[str, float | int | None]:
    if samples.shape[0] == 0:
        return {
            "accuracy": None,
            "cross_entropy": None,
            "sample_count": 0,
        }

    _, _, logits, _ = _forward_rnn(samples, temporal_summary_mode="last_mean_max", **model)
    probabilities = _softmax(logits)
    predictions = probabilities.argmax(axis=1)
    accuracy = float(np.mean(predictions == labels))
    row_indices = np.arange(labels.shape[0])
    cross_entropy = float(
        -np.mean(np.log(np.clip(probabilities[row_indices, labels], 1e-9, 1.0)))
    )
    return {
        "accuracy": accuracy,
        "cross_entropy": cross_entropy,
        "sample_count": int(samples.shape[0]),
    }


def train_classifier(config: TrainingConfig | None = None) -> dict[str, Any]:
    config = config or create_default_config()
    dataset_path = config.paths.feature_dataset
    if not dataset_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {dataset_path}")

    dataset = read_json(dataset_path)
    prepared_splits, labels = _prepare_dataset(dataset, config)
    if len(labels) < 2:
        raise ValueError("Training requires at least two labels.")
    if prepared_splits["train"].sample_count == 0:
        raise ValueError("Training requires at least one training sample.")

    mean, std = _normalize_splits(prepared_splits)
    model = _train_rnn_classifier(
        prepared_splits["train"].samples,
        prepared_splits["train"].labels,
        class_count=len(labels),
        hidden_size=config.training_hidden_size,
        epochs=config.training_epochs,
        learning_rate=config.training_learning_rate,
        l2=config.training_l2,
        seed=config.training_seed,
    )

    metrics = {
        split_name: _evaluate_split(
            split.samples,
            split.labels,
            model=model,
        )
        for split_name, split in prepared_splits.items()
    }

    artifact = {
        "class_count": len(labels),
        "feature_dimension": int(dataset["feature_dimension"]),
        "hidden_size": config.training_hidden_size,
        "input_frames": config.max_frames,
        "labels": labels,
        "metrics": metrics,
        "model_type": "temporal-rnn-classifier",
        "temporal_summary_mode": config.temporal_summary_mode,
        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
        "preprocessing": {
            "feature_contract_version": config.feature_contract_version,
            "feature_dimension": int(dataset["feature_dimension"]),
            "normalization": config.normalization_name,
            "sequence_resampling": config.sequence_resampling_name,
            "source": "training/export",
        },
        "sample_count": len(dataset["samples"]),
        "training": {
            "epochs": config.training_epochs,
            "hidden_size": config.training_hidden_size,
            "l2": config.training_l2,
            "learning_rate": config.training_learning_rate,
            "seed": config.training_seed,
            "temporal_summary_mode": config.temporal_summary_mode,
        },
        "weights": {
            "hidden_bias": model["hidden_bias"].tolist(),
            "hidden_weights": model["hidden_weights"].tolist(),
            "input_weights": model["input_weights"].tolist(),
            "output_bias": model["output_bias"].tolist(),
            "output_weights": model["output_weights"].tolist(),
        },
    }

    config.paths.model_output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = config.paths.model_output_dir / "model_artifact.json"
    write_json(artifact_path, artifact)
    return artifact


def main() -> int:
    config = create_default_config()
    try:
        artifact = train_classifier(config)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(error)
        if isinstance(error, FileNotFoundError):
            print("Run training/preprocess/build_feature_dataset.py first.")
        return 1

    artifact_path = config.paths.model_output_dir / "model_artifact.json"
    print(f"Wrote training artifact: {artifact_path}")
    print(f"Model type: {artifact['model_type']}")
    print(f"Train accuracy: {artifact['metrics']['train']['accuracy']:.3f}")
    if artifact["metrics"]["val"]["accuracy"] is not None:
        print(f"Val accuracy: {artifact['metrics']['val']['accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
