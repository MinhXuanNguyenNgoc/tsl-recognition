"""
Convert 88 browser capture JSONs → SPOTER CSV format for fine-tuning.

Missing body landmarks (neck, eyes, ears) are approximated:
  - neck   : midpoint(leftShoulder, rightShoulder)
  - leftEye: nose shifted slightly upward (used by SPOTER normalization for bounding box Y)
  - rightEye, leftEar, rightEar: zero-filled (not used in normalization formula)

Since captures are already signer-normalized by the browser pipeline,
pass normalize=False in the SPOTER dataset loader to avoid double normalization.

Usage:
    py -3.11 experiments/spoter/convert_captures_to_spoter_csv.py

Output:
    experiments/spoter/data/tsl_sentence_train.csv
    experiments/spoter/data/tsl_sentence_val.csv
    experiments/spoter/data/tsl_sentence_test.csv
"""

import json
from pathlib import Path

import pandas as pd

# ── SPOTER landmark definitions ───────────────────────────────────────────────

BODY_IDENTIFIERS = [
    "nose", "neck", "rightEye", "leftEye", "rightEar", "leftEar",
    "rightShoulder", "leftShoulder", "rightElbow", "leftElbow",
    "rightWrist", "leftWrist",
]

HAND_IDENTIFIERS = [
    "wrist", "indexTip", "indexDIP", "indexPIP", "indexMCP",
    "middleTip", "middleDIP", "middlePIP", "middleMCP",
    "ringTip", "ringDIP", "ringPIP", "ringMCP",
    "littleTip", "littleDIP", "littlePIP", "littleMCP",
    "thumbTip", "thumbIP", "thumbMP", "thumbCMC",
]

# _0 = left hand, _1 = right hand (matches czech_slr_dataset.py convention)
HAND_IDENTIFIERS_FULL = (
    [h + "_0" for h in HAND_IDENTIFIERS] +
    [h + "_1" for h in HAND_IDENTIFIERS]
)

ALL_IDENTIFIERS = BODY_IDENTIFIERS + HAND_IDENTIFIERS_FULL

# ── Feature vector layout (from feature_pipeline.js) ─────────────────────────
# Dims 0-26:   pose — 9 landmarks × 3 (x,y,z)
#   order: nose, leftShoulder, rightShoulder, leftElbow, rightElbow,
#          leftWrist, rightWrist, leftHip, rightHip
# Dims 27-89:  leftHand — 21 landmarks × 3, MediaPipe order
# Dims 90-152: rightHand — 21 landmarks × 3, MediaPipe order
# Dims 153+:   face, spatial features, velocities (not used here)

POSE_NAMES = [
    "nose", "leftShoulder", "rightShoulder",
    "leftElbow", "rightElbow",
    "leftWrist", "rightWrist",
    "leftHip", "rightHip",
]

# Reorder MediaPipe hand → SPOTER hand
# MediaPipe: [wrist(0), thumbCMC(1), thumbMP(2), thumbIP(3), thumbTip(4),
#             indexMCP(5), indexPIP(6), indexDIP(7), indexTip(8),
#             middleMCP(9), middlePIP(10), middleDIP(11), middleTip(12),
#             ringMCP(13), ringPIP(14), ringDIP(15), ringTip(16),
#             pinkyMCP(17), pinkyPIP(18), pinkyDIP(19), pinkyTip(20)]
# SPOTER: [wrist, indexTip, indexDIP, indexPIP, indexMCP,
#          middleTip, middleDIP, middlePIP, middleMCP,
#          ringTip, ringDIP, ringPIP, ringMCP,
#          littleTip, littleDIP, littlePIP, littleMCP,
#          thumbTip, thumbIP, thumbMP, thumbCMC]
HAND_REORDER = [0, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 4, 3, 2, 1]

LABEL_MAP = {
    "HOW_TO_GO_TAIPEI_101_STATION": 0,
    "MY_PHONE_LOST":                1,
    "WHERE_IS_THE_RESTROOM":        2,
    "CANT_EXIT_THE_STATION":        3,
}

DATASETS_DIR = Path(__file__).parent.parent.parent / "codedemo" / "training" / "datasets"
OUT_DIR = Path(__file__).parent / "data"
TARGET_FRAMES = 60


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_frame_landmarks(vector: list[float]) -> dict[str, list[float]]:
    """Return {landmark_name: [x, y]} for all SPOTER landmarks from one frame vector."""
    # Pose (dims 0-26)
    pose = {}
    for i, name in enumerate(POSE_NAMES):
        base = i * 3
        pose[name] = [vector[base], vector[base + 1]]

    lm: dict[str, list[float]] = {}

    # Known body landmarks
    lm["nose"]          = pose["nose"]
    lm["leftShoulder"]  = pose["leftShoulder"]
    lm["rightShoulder"] = pose["rightShoulder"]
    lm["leftElbow"]     = pose["leftElbow"]
    lm["rightElbow"]    = pose["rightElbow"]
    lm["leftWrist"]     = pose["leftWrist"]
    lm["rightWrist"]    = pose["rightWrist"]

    # Approximated: neck = midpoint of shoulders
    lm["neck"] = [
        (pose["leftShoulder"][0] + pose["rightShoulder"][0]) / 2,
        (pose["leftShoulder"][1] + pose["rightShoulder"][1]) / 2,
    ]

    # Approximated: leftEye slightly above nose
    # (used by SPOTER body normalization to set the top of the bounding box)
    lm["leftEye"] = [pose["nose"][0], pose["nose"][1] - 0.05]

    # Zero-filled (not used in SPOTER normalization formula)
    lm["rightEye"] = [0.0, 0.0]
    lm["leftEar"]  = [0.0, 0.0]
    lm["rightEar"] = [0.0, 0.0]

    # Left hand (dims 27-89): MediaPipe order → SPOTER order, _0 suffix
    for spoter_idx, mp_idx in enumerate(HAND_REORDER):
        base = 27 + mp_idx * 3
        name = HAND_IDENTIFIERS[spoter_idx] + "_0"
        lm[name] = [vector[base], vector[base + 1]]

    # Right hand (dims 90-152): MediaPipe order → SPOTER order, _1 suffix
    for spoter_idx, mp_idx in enumerate(HAND_REORDER):
        base = 90 + mp_idx * 3
        name = HAND_IDENTIFIERS[spoter_idx] + "_1"
        lm[name] = [vector[base], vector[base + 1]]

    return lm


def resample_vectors(vectors: list, target: int) -> list:
    n = len(vectors)
    if n == 0:
        return vectors
    if n >= target:
        return [vectors[round(i * (n - 1) / (target - 1))] for i in range(target)]
    return vectors + [vectors[-1]] * (target - n)


def convert_capture(path: Path, label: int) -> dict:
    """Convert one capture JSON to a SPOTER CSV row dict."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    vectors = [frame["vector"] for frame in data["feature_frames"]]
    vectors = resample_vectors(vectors, TARGET_FRAMES)

    # Per-landmark time-series: name → [(x,y), ...]
    series: dict[str, list] = {name: [] for name in ALL_IDENTIFIERS}

    for vec in vectors:
        frame_lm = extract_frame_landmarks(vec)
        for name in ALL_IDENTIFIERS:
            series[name].append(frame_lm[name])

    # Build row: each cell is a Python list serialized as string (SPOTER CSV format)
    row: dict = {}
    for name in ALL_IDENTIFIERS:
        row[name + "_X"] = str([lm[0] for lm in series[name]])
        row[name + "_Y"] = str([lm[1] for lm in series[name]])
    row["labels"] = label
    return row


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    manifest_path = DATASETS_DIR / "manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for sample in manifest["samples"]:
        gloss = sample["gloss"]
        if gloss not in LABEL_MAP:
            print(f"  [skip] unknown gloss: {gloss}")
            continue

        label = LABEL_MAP[gloss]
        source = DATASETS_DIR / sample["source"]
        split = sample["split"]

        if split not in splits:
            print(f"  [skip] unknown split: {split}")
            continue

        print(f"  [{split}] {gloss} -> label {label}  ({source.name})")
        try:
            row = convert_capture(source, label)
            splits[split].append(row)
        except Exception as e:
            print(f"    ERROR: {e}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split, rows in splits.items():
        if not rows:
            print(f"\n[{split}] No rows — skipping.")
            continue
        out_path = OUT_DIR / f"tsl_sentence_{split}.csv"
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        label_counts = pd.Series([r["labels"] for r in rows]).value_counts().sort_index().to_dict()
        print(f"\n[{split}] {len(rows)} rows -> {out_path.name}  labels: {label_counts}")

    print("\nDone.")
    print(f"Label map: {LABEL_MAP}")
    print("NOTE: Use normalize=False in CzechSLRDataset — captures are already signer-normalized.")


if __name__ == "__main__":
    main()
