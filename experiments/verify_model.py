"""
Verify Phase 1 model by running a corpus clip through the same Python
feature extractor used during training, then POSTing to the demo server.

Usage:
    py -3.11 experiments/verify_model.py
    py -3.11 experiments/verify_model.py --label GO --n 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from experiments.tsl_dataset.feature_extractor import extract_clip, make_landmarker

CLIPS_DIR = Path(__file__).parent / "tsl_dataset" / "clips"
SERVER = "http://127.0.0.1:8020/recognize"


def post_features(frames: list[list[float]], label: str) -> dict:
    payload = json.dumps({
        "sessionId": "verify",
        "segmentId": f"verify-{label}",
        "startTimestampMs": 0,
        "endTimestampMs": len(frames) * 33,
        "fps": 30,
        "partial": False,
        "features": {
            "frames": len(frames),
            "dimension": 180,
            "data": [v for row in frames for v in row],
        },
        "quality": {
            "faceVisibleRatio": 1.0,
            "leftHandVisibleRatio": 1.0,
            "rightHandVisibleRatio": 1.0,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        SERVER,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default=None, help="Specific label folder (e.g. GO)")
    parser.add_argument("--n", type=int, default=5, help="Number of clips to test")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not CLIPS_DIR.exists():
        print(f"ERROR: {CLIPS_DIR} not found")
        sys.exit(1)

    # Collect clips
    if args.label:
        label_dirs = [CLIPS_DIR / args.label]
    else:
        label_dirs = sorted(d for d in CLIPS_DIR.iterdir() if d.is_dir())

    clips = []
    for label_dir in label_dirs:
        for clip in sorted(label_dir.glob("*_x10.mp4")):  # use 1.0x speed only
            clips.append((label_dir.name, clip))

    if not clips:
        print("No clips found.")
        sys.exit(1)

    random.seed(42)
    random.shuffle(clips)
    clips = clips[:args.n]

    print(f"Loading MediaPipe landmarker...")
    landmarker = make_landmarker()

    print(f"Testing {len(clips)} clips against {SERVER}\n")
    print(f"{'TRUE LABEL':<20} {'PREDICTED':<20} {'CONF':>6}  CORRECT?")
    print("-" * 60)

    correct = 0
    for true_label, clip_path in clips:
        features = extract_clip(clip_path, landmarker)
        if features.shape[0] == 0:
            print(f"{true_label:<20} {'[no pose detected]':<20}")
            continue

        frames = features.tolist()
        try:
            result = post_features(frames, true_label)
        except Exception as e:
            print(f"{true_label:<20} ERROR: {e}")
            continue

        predicted = result.get("gloss_text") or result.get("text", "?")
        conf = result.get("confidence", 0)
        ok = "YES" if predicted.strip() == true_label else "NO "
        if predicted.strip() == true_label:
            correct += 1
        print(f"{true_label:<20} {predicted:<20} {conf:>6.1%}  {ok}")

    landmarker.close()
    print("-" * 60)
    print(f"Accuracy: {correct}/{len(clips)} = {correct/len(clips):.0%}")


if __name__ == "__main__":
    main()
