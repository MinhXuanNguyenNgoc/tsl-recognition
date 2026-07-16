from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TrainingPaths:
    root: Path
    dataset_manifest: Path
    feature_dataset: Path
    labels_path: Path
    model_output_dir: Path
    export_output_dir: Path


@dataclass(slots=True)
class TrainingConfig:
    feature_dimension: int
    feature_contract_version: str
    max_frames: int
    min_frames: int
    normalization_name: str
    sequence_resampling_name: str
    temporal_summary_mode: str
    top_k: int
    training_hidden_size: int
    training_epochs: int
    training_l2: float
    training_learning_rate: float
    training_seed: int
    paths: TrainingPaths


def create_default_config(root: Path | None = None) -> TrainingConfig:
    training_root = (root or Path(__file__).resolve().parent).resolve()
    datasets_dir = training_root / "datasets"
    artifacts_dir = training_root / "artifacts"
    return TrainingConfig(
        feature_dimension=372,
        feature_contract_version="holistic-live.v1",
        max_frames=160,
        min_frames=8,
        normalization_name="signer-torso-relative",
        sequence_resampling_name="linear",
        temporal_summary_mode="last_mean_max",
        top_k=3,
        training_hidden_size=48,
        training_epochs=220,
        training_l2=1e-4,
        training_learning_rate=0.15,
        training_seed=7,
        paths=TrainingPaths(
            root=training_root,
            dataset_manifest=datasets_dir / "manifest.json",
            feature_dataset=artifacts_dir / "feature_dataset.json",
            labels_path=artifacts_dir / "labels.txt",
            model_output_dir=artifacts_dir / "model",
            export_output_dir=artifacts_dir / "export",
        ),
    )
