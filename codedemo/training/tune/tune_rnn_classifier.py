from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

from training.common.io_utils import write_json
from training.config import TrainingConfig, create_default_config
from training.train.train_tsl_classifier import train_classifier


def _candidate_values(default: TrainingConfig) -> dict[str, list[Any]]:
    return {
        "training_hidden_size": [max(16, default.training_hidden_size // 2), default.training_hidden_size, default.training_hidden_size * 2],
        "training_epochs": [max(120, default.training_epochs // 2), default.training_epochs],
        "training_learning_rate": [0.05, default.training_learning_rate],
        "training_l2": [default.training_l2, 5e-4],
    }


def _score_candidate(artifact: dict[str, Any]) -> tuple[float, float]:
    val_metrics = artifact["metrics"]["val"]
    train_metrics = artifact["metrics"]["train"]
    val_top1 = val_metrics["accuracy"]
    val_loss = val_metrics["cross_entropy"]
    train_top1 = train_metrics["accuracy"]
    if val_top1 is None:
        val_top1 = train_top1 if train_top1 is not None else 0.0
    if val_loss is None:
        val_loss = train_metrics["cross_entropy"] if train_metrics["cross_entropy"] is not None else 999.0
    return float(val_top1), -float(val_loss)


def run_tuning(config: TrainingConfig | None = None) -> dict[str, Any]:
    config = config or create_default_config()
    grid = _candidate_values(config)
    evaluations = []
    best_artifact: dict[str, Any] | None = None
    best_score: tuple[float, float] | None = None

    for hidden_size, epochs, learning_rate, l2 in product(
        grid["training_hidden_size"],
        grid["training_epochs"],
        grid["training_learning_rate"],
        grid["training_l2"],
    ):
        candidate_config = replace(
            config,
            training_hidden_size=int(hidden_size),
            training_epochs=int(epochs),
            training_learning_rate=float(learning_rate),
            training_l2=float(l2),
        )
        artifact = train_classifier(candidate_config)
        score = _score_candidate(artifact)
        evaluations.append(
            {
                "metrics": artifact["metrics"],
                "score": {
                    "primary_top1": score[0],
                    "secondary_neg_loss": score[1],
                },
                "training": artifact["training"],
            }
        )
        if best_score is None or score > best_score:
            best_score = score
            best_artifact = artifact

    assert best_artifact is not None
    tuning_report = {
        "best_training": best_artifact["training"],
        "best_metrics": best_artifact["metrics"],
        "candidates": evaluations,
        "selection_rule": "maximize val accuracy, then minimize val cross-entropy",
    }

    report_path = config.paths.model_output_dir / "tuning_report.json"
    write_json(report_path, tuning_report)
    return {
        "artifact": best_artifact,
        "report_path": str(report_path),
        "report": tuning_report,
    }


def main() -> int:
    try:
        result = run_tuning()
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(error)
        print("Run training/preprocess/build_feature_dataset.py first and ensure the dataset has train samples.")
        return 1

    best = result["artifact"]
    print("Completed RNN tuning sweep.")
    print(
        "Best config: "
        f"hidden={best['training']['hidden_size']} "
        f"epochs={best['training']['epochs']} "
        f"lr={best['training']['learning_rate']} "
        f"l2={best['training']['l2']}"
    )
    print(f"Best val accuracy: {best['metrics']['val']['accuracy']}")
    print(f"Wrote tuning report: {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
