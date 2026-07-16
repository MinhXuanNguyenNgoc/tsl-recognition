"""
Extract 180-dim skeleton features from TSL word clips.

Usage (single-clip test):
    py -3.11 experiments/tsl_dataset/feature_extractor.py --clip path/to/clip.mp4

Features per frame (180-dim total):
    Left hand  : 21 keypoints x (x,y) = 42 dims
    Right hand : 21 keypoints x (x,y) = 42 dims
    Body       :  8 keypoints x (x,y) = 16 dims
    Face       : 40 keypoints x (x,y) = 80 dims

Normalization:
    Origin = midpoint(left_shoulder, right_shoulder)
    Scale  = shoulder width (Euclidean distance)
    Applied to all coordinates before stacking.
"""

import math
import sys
from pathlib import Path

import av
import mediapipe as mp
import numpy as np

# Use the prebuilt-wheel API (same style as tools/holistic_mvp_image.py)
BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionTaskRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = (
    Path(__file__).parent.parent.parent
    / "codedemo" / "mediapipe" / "models" / "holistic_landmarker.task"
)

FEATURE_DIM = 180

# Pose landmark indices for body features (shoulders, elbows, wrists, hips)
BODY_IDX = [11, 12, 13, 14, 15, 16, 23, 24]

# Face landmark indices: left eyebrow (10) + right eyebrow (10) + outer mouth (20)
FACE_IDX = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,         # left eyebrow
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,  # right eyebrow
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,        # mouth outer top
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,     # mouth outer bottom
]


def make_landmarker(model_path: Path = MODEL_PATH) -> HolisticLandmarker:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Copy holistic_landmarker.task to codedemo/mediapipe/models/"
        )
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionTaskRunningMode.IMAGE,  # stateless per frame — no timestamp/resolution state between clips
        min_face_detection_confidence=0.5,
        min_face_suppression_threshold=0.3,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_suppression_threshold=0.3,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )
    return HolisticLandmarker.create_from_options(options)


def _frame_features(result) -> np.ndarray | None:
    """Extract normalized 180-dim vector from one detection result.

    Returns None if pose is not detected (cannot normalize without shoulders).
    """
    pose = result.pose_landmarks
    if not pose or len(pose) < 25:
        return None

    ls, rs = pose[11], pose[12]  # left/right shoulder
    ox = (ls.x + rs.x) / 2
    oy = (ls.y + rs.y) / 2
    scale = math.sqrt((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2)
    if scale < 1e-6:
        return None

    def norm(p):
        return [(p.x - ox) / scale, (p.y - oy) / scale]

    features: list[float] = []

    # Hands: 84 dims
    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
        if hand:
            for p in hand:
                features.extend(norm(p))
        else:
            features.extend([0.0] * 42)

    # Body: 16 dims
    for i in BODY_IDX:
        features.extend(norm(pose[i]))

    # Face: 80 dims
    face = result.face_landmarks
    if face and len(face) > max(FACE_IDX):
        for i in FACE_IDX:
            features.extend(norm(face[i]))
    else:
        features.extend([0.0] * 80)

    return np.array(features, dtype=np.float32)


def extract_clip(
    video_path: Path,
    landmarker: HolisticLandmarker,
) -> np.ndarray:
    """Run MediaPipe IMAGE mode on each frame of a clip → shape (T, 180).

    IMAGE mode is stateless per frame — safe to reuse one landmarker across
    clips of different resolutions. Frames where pose is not detected are dropped.
    Returns shape (0, 180) if nothing detected.
    """
    frames: list[np.ndarray] = []

    with av.open(str(video_path)) as container:
        video_stream = container.streams.video[0]
        video_stream.thread_type = "AUTO"

        for frame in container.decode(video_stream):
            # Resize to fixed resolution — SegmentationSmoothingCalculator in
            # MediaPipe keeps internal state on frame size even in IMAGE mode,
            # causing crashes when clips from different source videos mix resolutions.
            frame = frame.reformat(width=640, height=360, format="rgb24")
            rgb = frame.to_ndarray(format="rgb24")
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            feat = _frame_features(result)
            if feat is not None:
                frames.append(feat)

    if not frames:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack(frames)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import argparse

    parser = argparse.ArgumentParser(description="Test feature extractor on one clip")
    parser.add_argument("--clip", type=Path, required=True, help="Path to .mp4 clip")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    print(f"Model : {args.model}")
    print(f"Clip  : {args.clip}")

    landmarker = make_landmarker(args.model)
    try:
        features = extract_clip(args.clip, landmarker)
    finally:
        landmarker.close()

    print(f"Shape : {features.shape}  (frames x dims)")
    if features.shape[0] > 0:
        print(f"Range : [{features.min():.3f}, {features.max():.3f}]")
        print("OK")
    else:
        print("WARNING: no frames extracted — pose not detected?")


if __name__ == "__main__":
    main()
