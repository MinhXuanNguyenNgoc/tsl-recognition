"""
Run MediaPipe on all clips and save per-clip feature sequences as .npy files.

Usage:
    py -3.11 experiments/tsl_dataset/build_features.py
    py -3.11 experiments/tsl_dataset/build_features.py --workers 2
    py -3.11 experiments/tsl_dataset/build_features.py --label SELF GO  # subset

Output:
    experiments/tsl_dataset/features/<LABEL>/<clip_stem>.npy
    Each .npy has shape (T, 180) — T varies per clip.

Clips where MediaPipe detects 0 usable frames are skipped and logged to
features/_skipped.txt for review.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from feature_extractor import FEATURE_DIM, make_landmarker, extract_clip

CLIPS_DIR   = Path(__file__).parent / "clips"
FEATURES_DIR = Path(__file__).parent / "features"


def process_label(label: str, overwrite: bool) -> tuple[int, int, list[str]]:
    """Process all clips for one label. Returns (saved, skipped, skip_paths)."""
    clip_dir = CLIPS_DIR / label
    feat_dir = FEATURES_DIR / label
    feat_dir.mkdir(parents=True, exist_ok=True)

    clips = sorted(clip_dir.glob("*.mp4"))
    saved, skipped = 0, 0
    skip_paths: list[str] = []

    landmarker = make_landmarker()
    try:
        for clip in clips:
            out = feat_dir / (clip.stem + ".npy")
            if out.exists() and not overwrite:
                saved += 1
                continue
            features = extract_clip(clip, landmarker)
            if features.shape[0] == 0:
                skipped += 1
                skip_paths.append(str(clip))
            else:
                np.save(str(out), features)
                saved += 1
    finally:
        landmarker.close()

    return saved, skipped, skip_paths


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Build .npy feature dataset from clips")
    parser.add_argument(
        "--label", nargs="+", default=None,
        help="Process only these labels (default: all)"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-extract even if .npy already exists"
    )
    args = parser.parse_args()

    if not CLIPS_DIR.exists():
        print(f"ERROR: clips/ not found at {CLIPS_DIR}")
        sys.exit(1)

    all_labels = sorted(d.name for d in CLIPS_DIR.iterdir() if d.is_dir())
    labels = args.label if args.label else all_labels
    invalid = [l for l in labels if l not in all_labels]
    if invalid:
        print(f"ERROR: unknown label(s): {invalid}")
        sys.exit(1)

    total_clips = sum(len(list((CLIPS_DIR / l).glob("*.mp4"))) for l in labels)
    print(f"Labels   : {len(labels)}")
    print(f"Clips    : {total_clips}")
    print(f"Output   : {FEATURES_DIR}")
    print()

    all_skipped: list[str] = []
    total_saved = 0
    t0 = time.time()

    for i, label in enumerate(labels, 1):
        n_clips = len(list((CLIPS_DIR / label).glob("*.mp4")))
        print(f"[{i}/{len(labels)}] {label} ({n_clips} clips)...", end=" ", flush=True)
        saved, skipped, skip_paths = process_label(label, args.overwrite)
        all_skipped.extend(skip_paths)
        total_saved += saved
        elapsed = time.time() - t0
        print(f"saved={saved}  skipped={skipped}  ({elapsed:.0f}s elapsed)")

    # Write skip log
    skip_log = FEATURES_DIR / "_skipped.txt"
    if all_skipped:
        skip_log.write_text("\n".join(all_skipped), encoding="utf-8")
        print(f"\nSkipped {len(all_skipped)} clips (no pose detected) → {skip_log}")
    elif skip_log.exists():
        skip_log.unlink()

    elapsed_total = time.time() - t0
    print(f"\nDone. {total_saved} clips saved in {elapsed_total:.0f}s")
    print(f"Feature files: {FEATURES_DIR}")


if __name__ == "__main__":
    main()
