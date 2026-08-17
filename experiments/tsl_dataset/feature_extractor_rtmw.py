"""
Extract 180-dim skeleton features from TSL word clips using RTMW (rtmlib).

Drop-in replacement for feature_extractor.py — same output shape (T, 180),
same normalization scheme, same API.  The only change is the landmark source:
MediaPipe Holistic → RTMW whole-body (133 COCO-WholeBody keypoints).

Usage (single-clip test):
    py -3.11 experiments/tsl_dataset/feature_extractor_rtmw.py --clip path/to/clip.mp4

Installation:
    pip install rtmlib

Feature layout (180-dim total, identical to MediaPipe extractor):
    Left hand  : 21 kp × (x,y) = 42 dims  [RTMW kp 91–111]
    Right hand : 21 kp × (x,y) = 42 dims  [RTMW kp 112–132]
    Body       :  8 kp × (x,y) = 16 dims  [RTMW kp 5–12, COCO shoulders/elbows/wrists/hips]
    Face       : 40 kp × (x,y) = 80 dims  [RTMW face subset, see FACE_IDX below]

Normalization (identical to feature_extractor.py):
    Origin = midpoint(left_shoulder[5], right_shoulder[6])
    Scale  = shoulder width (Euclidean distance in pixel space)

RTMW COCO-WholeBody 133-kp layout:
    0–16   : body (COCO 17-kp)
    17–22  : feet (6 kp)
    23–90  : face (68 kp, 300W convention)
    91–111 : left hand (21 kp)
    112–132: right hand (21 kp)

Face 68-kp (300W convention, face-local index → global = local + 23):
    0–16   : jaw (17 kp)
    17–21  : right eyebrow (5 kp)  → global 40–44
    22–26  : left eyebrow  (5 kp)  → global 45–49
    27–30  : nose bridge   (4 kp)  → global 50–53
    31–35  : nose bottom   (5 kp)  → global 54–58
    36–41  : right eye     (6 kp)  → global 59–64
    42–47  : left eye      (6 kp)  → global 65–70
    48–59  : outer mouth  (12 kp)  → global 71–82
    60–67  : inner mouth   (8 kp)  → global 83–90
"""

import math
import sys
from pathlib import Path

import av
import numpy as np

# Add PyTorch's bundled cuDNN/CUDA DLLs to the Windows DLL search path so that
# onnxruntime-gpu can find them without a separate system-wide cuDNN installation.
import os
try:
    import torch as _torch
    from pathlib import Path as _Path
    _torch_lib = _Path(_torch.__file__).parent / 'lib'
    if _torch_lib.exists():
        os.add_dll_directory(str(_torch_lib))
except Exception:
    pass

FEATURE_DIM = 180

# Body keypoints to extract (COCO indices — equivalent to MediaPipe BODY_IDX [11,12,13,14,15,16,23,24])
# COCO 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow,
#      9=left_wrist, 10=right_wrist, 11=left_hip, 12=right_hip
BODY_IDX = [5, 6, 7, 8, 9, 10, 11, 12]

# Face keypoints (global RTMW indices) — 40 kp covering the same anatomical regions
# as MediaPipe's FACE_IDX (eyebrows + mouth), with eyes added to fill 40 total.
FACE_IDX = [
    40, 41, 42, 43, 44,           # right eyebrow (5)
    45, 46, 47, 48, 49,           # left eyebrow  (5)
    59, 60, 61, 62, 63, 64,       # right eye     (6)
    65, 66, 67, 68, 69, 70,       # left eye      (6)
    71, 72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82,           # outer mouth  (12)
    83, 84, 85, 86, 87, 88,       # inner mouth   (6 of 8)
]  # 5+5+6+6+12+6 = 40 kp → 80 dims

# RTMW keypoint slice indices
LEFT_HAND_SLICE  = slice(91, 112)   # 21 kp
RIGHT_HAND_SLICE = slice(112, 133)  # 21 kp

# Confidence thresholds
SHOULDER_CONF_MIN = 0.3   # drop frame if either shoulder is below this
HAND_CONF_MIN     = 0.2   # zero out hand if mean hand confidence below this


def make_model(device: str = "cuda", backend: str = "onnxruntime"):
    """Create and return an RTMW whole-body model via rtmlib."""
    try:
        from rtmlib import Wholebody
    except ImportError:
        raise ImportError(
            "rtmlib is not installed. Run: pip install rtmlib"
        )
    # 'balanced' → RTMDet-nano detector + RTMW-l pose model
    return Wholebody(
        to_openpose=False,
        mode="balanced",
        backend=backend,
        device=device,
    )


def _select_person(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (kp, sc) for the most confidently detected person, or None."""
    if keypoints is None or len(keypoints) == 0:
        return None
    # Pick person with highest mean score across body keypoints (0–16)
    body_mean = scores[:, :17].mean(axis=1)
    best = int(body_mean.argmax())
    return keypoints[best], scores[best]


def _frame_features(kp: np.ndarray, sc: np.ndarray) -> np.ndarray | None:
    """
    Extract normalized 180-dim vector from one RTMW detection.

    kp : (133, 2) pixel (x, y)
    sc : (133,) confidence scores
    Returns None if shoulders not confidently detected (cannot normalize).
    """
    # Require shoulders to be detected for normalization
    ls_score = sc[5]
    rs_score = sc[6]
    if ls_score < SHOULDER_CONF_MIN or rs_score < SHOULDER_CONF_MIN:
        return None

    ls = kp[5]   # left shoulder (x, y)
    rs = kp[6]   # right shoulder (x, y)
    ox = (ls[0] + rs[0]) / 2
    oy = (ls[1] + rs[1]) / 2
    scale = math.sqrt((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2)
    if scale < 1e-6:
        return None

    def norm(p):
        return [(p[0] - ox) / scale, (p[1] - oy) / scale]

    features: list[float] = []

    # Left hand: 42 dims
    lh_kp = kp[LEFT_HAND_SLICE]
    lh_sc = sc[LEFT_HAND_SLICE]
    if lh_sc.mean() >= HAND_CONF_MIN:
        for p in lh_kp:
            features.extend(norm(p))
    else:
        features.extend([0.0] * 42)

    # Right hand: 42 dims
    rh_kp = kp[RIGHT_HAND_SLICE]
    rh_sc = sc[RIGHT_HAND_SLICE]
    if rh_sc.mean() >= HAND_CONF_MIN:
        for p in rh_kp:
            features.extend(norm(p))
    else:
        features.extend([0.0] * 42)

    # Body: 16 dims
    for i in BODY_IDX:
        features.extend(norm(kp[i]))

    # Face: 80 dims
    for i in FACE_IDX:
        features.extend(norm(kp[i]))

    return np.array(features, dtype=np.float32)


def extract_clip(video_path: Path, model) -> np.ndarray:
    """
    Run RTMW on each frame of a clip → shape (T, 180).

    Frames where shoulders are not confidently detected are dropped.
    Returns shape (0, 180) if nothing detected.
    """
    frames: list[np.ndarray] = []

    with av.open(str(video_path)) as container:
        video_stream = container.streams.video[0]
        video_stream.thread_type = "AUTO"

        for frame in container.decode(video_stream):
            frame = frame.reformat(width=640, height=360, format="rgb24")
            rgb = frame.to_ndarray(format="rgb24")
            bgr = rgb[:, :, ::-1]  # rtmlib expects BGR (OpenCV convention)

            keypoints, scores = model(bgr)
            person = _select_person(keypoints, scores)
            if person is None:
                continue

            kp, sc = person
            feat = _frame_features(kp, sc)
            if feat is not None:
                frames.append(feat)

    if not frames:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack(frames)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import argparse

    parser = argparse.ArgumentParser(description="Test RTMW feature extractor on one clip")
    parser.add_argument("--clip", type=Path, required=True, help="Path to .mp4 clip")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--backend", default="onnxruntime")
    args = parser.parse_args()

    print(f"Device  : {args.device}")
    print(f"Backend : {args.backend}")
    print(f"Clip    : {args.clip}")

    model = make_model(device=args.device, backend=args.backend)
    features = extract_clip(args.clip, model)

    print(f"Shape   : {features.shape}  (frames x dims)")
    if features.shape[0] > 0:
        print(f"Range   : [{features.min():.3f}, {features.max():.3f}]")
        print("OK")
    else:
        print("WARNING: no frames extracted — pose not detected?")


if __name__ == "__main__":
    main()
