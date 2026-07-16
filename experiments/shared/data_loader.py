"""Standalone TSL dataset loader for experiments.

Reads directly from codedemo/training/datasets/ — no codedemo imports needed.
Returns numpy arrays ready for PyTorch training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "codedemo" / "training" / "datasets" / "manifest.json"
FEATURE_DIM = 372
MAX_FRAMES = 160
LABELS = [
    "CANT_EXIT_THE_STATION",
    "HOW_TO_GO_TAIPEI_101_STATION",
    "MY_PHONE_LOST",
    "WHERE_IS_THE_RESTROOM",
]
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}


def _parse_feature_window(payload: dict) -> np.ndarray:
    """Parse a capture JSON file into a (frames, FEATURE_DIM) float32 array."""
    if "features" in payload and isinstance(payload["features"], dict):
        base = payload["features"]
    elif "feature_window" in payload:
        base = payload["feature_window"]
    elif "feature_frames" in payload:
        vectors = [frame["vector"] for frame in payload["feature_frames"]]
        arr = np.array(vectors, dtype=np.float32)
        return arr
    else:
        base = payload

    frames = int(base["frames"])
    data = np.array(base["data"], dtype=np.float32).reshape(frames, -1)
    return data


def _resample(arr: np.ndarray, target: int) -> np.ndarray:
    """Resample a (T, D) sequence to exactly `target` frames."""
    T = len(arr)
    if T == target:
        return arr
    if T > target:
        indices = np.round(np.linspace(0, T - 1, target)).astype(int)
        return arr[indices]
    # pad by repeating last frame
    pad = np.tile(arr[-1:], (target - T, 1))
    return np.concatenate([arr, pad], axis=0)


def load_split(
    split: Literal["train", "val", "test"],
    *,
    manifest_path: Path = MANIFEST_PATH,
    max_frames: int = MAX_FRAMES,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load one split from the manifest.

    Returns:
        X: float32 array of shape (N, max_frames, FEATURE_DIM)
        y: int64 array of shape (N,)  — label indices
        sample_ids: list of N sample_id strings
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_dir = manifest_path.parent

    X, y, ids = [], [], []
    for entry in manifest["samples"]:
        if entry["split"] != split:
            continue
        gloss = entry["gloss"]
        if gloss not in LABEL_TO_IDX:
            continue

        source_path = dataset_dir / entry["source"]
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        frames = _parse_feature_window(payload)
        frames = _resample(frames, max_frames)

        X.append(frames)
        y.append(LABEL_TO_IDX[gloss])
        ids.append(entry["sample_id"])

    return (
        np.stack(X).astype(np.float32),
        np.array(y, dtype=np.int64),
        ids,
    )


def load_all() -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Load train, val, test splits. Returns dict with keys 'train', 'val', 'test'."""
    return {split: load_split(split) for split in ("train", "val", "test")}


def dataset_summary(manifest_path: Path = MANIFEST_PATH) -> None:
    """Print a summary table of the dataset."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from collections import Counter
    counts: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    signers: dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for e in manifest["samples"]:
        counts[e["split"]][e["gloss"]] += 1
        signers[e["split"]].add(e["signer_id"])

    print(f"{'Class':<40} {'train':>6} {'val':>6} {'test':>6}")
    print("-" * 62)
    for label in LABELS:
        print(f"{label:<40} {counts['train'][label]:>6} {counts['val'][label]:>6} {counts['test'][label]:>6}")
    print("-" * 62)
    total = {s: sum(counts[s].values()) for s in ("train", "val", "test")}
    print(f"{'TOTAL':<40} {total['train']:>6} {total['val']:>6} {total['test']:>6}")
    print()
    for s in ("train", "val", "test"):
        print(f"  {s}: signers = {sorted(signers[s])}")


if __name__ == "__main__":
    dataset_summary()
