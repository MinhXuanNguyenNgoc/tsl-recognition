"""
Re-extract all TSL clips using RTMW (rtmlib) and save per-clip feature sequences.

Drop-in replacement for build_features.py.  Output goes to features_rtmw/ so
it lives alongside the existing MediaPipe features/ without overwriting anything.

Usage:
    py -3.11 experiments/tsl_dataset/build_features_rtmw.py
    py -3.11 experiments/tsl_dataset/build_features_rtmw.py --device cpu
    py -3.11 experiments/tsl_dataset/build_features_rtmw.py --label SELF GO

Output:
    experiments/tsl_dataset/features_rtmw/<LABEL>/<clip_stem>.npy
    Each .npy has shape (T, 180) — same format as MediaPipe features/.

Installation:
    pip install rtmlib
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CLIPS_DIR    = Path(__file__).parent / "clips"
FEATURES_DIR = Path(__file__).parent / "features_rtmw"


def process_label(
    label: str,
    model,
    overwrite: bool,
) -> tuple[int, int, list[str]]:
    from feature_extractor_rtmw import extract_clip

    clip_dir = CLIPS_DIR / label
    feat_dir = FEATURES_DIR / label
    feat_dir.mkdir(parents=True, exist_ok=True)

    clips = sorted(clip_dir.glob("*.mp4"))
    saved, skipped = 0, 0
    skip_paths: list[str] = []
    t0 = time.time()

    for j, clip in enumerate(clips, 1):
        out = feat_dir / (clip.stem + ".npy")
        if out.exists() and not overwrite:
            saved += 1
            if j % 50 == 0:
                print(f"  {j}/{len(clips)}", end=" ", flush=True)
            continue
        features = extract_clip(clip, model)
        if features.shape[0] == 0:
            skipped += 1
            skip_paths.append(str(clip))
        else:
            np.save(str(out), features)
            saved += 1
        if j % 50 == 0:
            elapsed = time.time() - t0
            rate = j / elapsed
            eta = (len(clips) - j) / rate if rate > 0 else 0
            print(f"  {j}/{len(clips)} ({rate:.1f} clips/s, ETA {eta/60:.0f}m)", end=" ", flush=True)

    return saved, skipped, skip_paths


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Build RTMW feature dataset from clips")
    parser.add_argument("--label", nargs="+", default=None,
                        help="Process only these labels (default: all)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract even if .npy already exists")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--backend", default="onnxruntime")
    args = parser.parse_args()

    if not CLIPS_DIR.exists():
        print(f"ERROR: clips/ not found at {CLIPS_DIR}")
        sys.exit(1)

    from feature_extractor_rtmw import make_model
    print(f"Loading RTMW model (device={args.device}, backend={args.backend})...")
    model = make_model(device=args.device, backend=args.backend)
    print("Model loaded.\n")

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
        saved, skipped, skip_paths = process_label(label, model, args.overwrite)
        all_skipped.extend(skip_paths)
        total_saved += saved
        elapsed = time.time() - t0
        print(f"saved={saved}  skipped={skipped}  ({elapsed:.0f}s elapsed)")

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
