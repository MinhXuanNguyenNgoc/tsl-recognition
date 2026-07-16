"""OpenCV-based renderer for holistic results."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .schema import HolisticFrameResult, NormalizedPoint


def _draw_points(
    frame: np.ndarray,
    points: Iterable[NormalizedPoint],
    color: tuple[int, int, int],
    radius: int,
) -> None:
  import cv2

  height, width = frame.shape[:2]
  for point in points:
    x = int(point.x * width)
    y = int(point.y * height)
    if 0 <= x < width and 0 <= y < height:
      cv2.circle(frame, (x, y), radius, color, thickness=-1)


def draw_result(
    frame_bgr: np.ndarray,
    result: HolisticFrameResult,
    show_fps: bool = False,
    fps: float | None = None,
) -> np.ndarray:
  import cv2

  output = frame_bgr.copy()
  _draw_points(output, result.face_landmarks, (200, 200, 200), 1)
  _draw_points(output, result.pose_landmarks, (0, 255, 0), 3)
  _draw_points(output, result.left_hand_landmarks, (0, 0, 255), 3)
  _draw_points(output, result.right_hand_landmarks, (255, 0, 0), 3)

  label = (
      f"face={len(result.face_landmarks)} pose={len(result.pose_landmarks)} "
      f"lh={len(result.left_hand_landmarks)} rh={len(result.right_hand_landmarks)}"
  )
  cv2.putText(
      output,
      label,
      (12, 24),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (255, 255, 255),
      2,
      cv2.LINE_AA,
  )
  if show_fps and fps is not None:
    cv2.putText(
        output,
        f"FPS {fps:.1f}",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
  return output
