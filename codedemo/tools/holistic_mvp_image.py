"""Run holistic landmarker image inference with the prebuilt mediapipe wheel.

This script is separate from the repo-local `mediapipe.examples.python`
scaffold because the scaffold imports the source tree package, which expects a
built `libmediapipe.dll`. This runner is meant for the practical Windows MVP
path using a Python 3.11 virtualenv plus the prebuilt `mediapipe` wheel.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# The prebuilt mediapipe wheel pulls in matplotlib on import. Point its config
# directory at a writable repo-local path before importing mediapipe.
_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / ".mplconfig"))

import cv2
import mediapipe as mp


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description="Run HolisticLandmarker on a single image."
  )
  parser.add_argument("--model", required=True, type=Path, help="Path to a .task model bundle.")
  parser.add_argument("--input", required=True, type=Path, help="Path to an input image.")
  parser.add_argument("--output", required=True, type=Path, help="Path to the annotated output image.")
  parser.add_argument("--json", required=True, type=Path, help="Path to the JSON result output.")
  parser.add_argument(
      "--output-face-blendshapes",
      action="store_true",
      help="Request face blendshape scores.",
  )
  return parser


def _draw_landmarks(
    image_bgr,
    landmarks,
    width: int,
    height: int,
    color: tuple[int, int, int],
    radius: int,
) -> None:
  for landmark in landmarks:
    x = int(landmark.x * width)
    y = int(landmark.y * height)
    if 0 <= x < width and 0 <= y < height:
      cv2.circle(image_bgr, (x, y), radius, color, thickness=-1)


def main() -> int:
  parser = build_parser()
  args = parser.parse_args()

  image_bgr = cv2.imread(str(args.input))
  if image_bgr is None:
    raise FileNotFoundError(f"Could not decode image at {args.input}")

  image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
  mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

  BaseOptions = mp.tasks.BaseOptions
  HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
  HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
  RunningMode = mp.tasks.vision.RunningMode

  options = HolisticLandmarkerOptions(
      base_options=BaseOptions(model_asset_path=str(args.model)),
      running_mode=RunningMode.IMAGE,
      output_face_blendshapes=args.output_face_blendshapes,
  )

  with HolisticLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)

  height, width = image_bgr.shape[:2]
  _draw_landmarks(image_bgr, result.face_landmarks, width, height, (200, 200, 200), 1)
  _draw_landmarks(image_bgr, result.pose_landmarks, width, height, (0, 255, 0), 3)
  _draw_landmarks(
      image_bgr, result.left_hand_landmarks, width, height, (0, 0, 255), 3
  )
  _draw_landmarks(
      image_bgr, result.right_hand_landmarks, width, height, (255, 0, 0), 3
  )

  payload = {
      "face_landmarks": len(result.face_landmarks),
      "pose_landmarks": len(result.pose_landmarks),
      "left_hand_landmarks": len(result.left_hand_landmarks),
      "right_hand_landmarks": len(result.right_hand_landmarks),
      "face_blendshapes": [
          {
              "category_name": item.category_name,
              "score": float(item.score),
              "display_name": item.display_name,
              "index": item.index,
          }
          for item in (result.face_blendshapes or [])
      ],
  }

  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.json.parent.mkdir(parents=True, exist_ok=True)
  if not cv2.imwrite(str(args.output), image_bgr):
    raise RuntimeError(f"Failed to write annotated image to {args.output}")
  args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

  print(
      json.dumps(
          {
              "output_image": str(args.output),
              "output_json": str(args.json),
              "face_landmarks": payload["face_landmarks"],
              "pose_landmarks": payload["pose_landmarks"],
              "left_hand_landmarks": payload["left_hand_landmarks"],
              "right_hand_landmarks": payload["right_hand_landmarks"],
              "blendshapes": len(payload["face_blendshapes"]),
          },
          indent=2,
      )
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
