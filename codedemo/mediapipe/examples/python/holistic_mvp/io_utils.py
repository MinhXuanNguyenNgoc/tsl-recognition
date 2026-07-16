"""Input and output helpers for the holistic MVP."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mediapipe.tasks.python.vision.core.image import Image, ImageFormat


def read_bgr_image(path: Path) -> np.ndarray:
  import cv2

  frame = cv2.imread(str(path))
  if frame is None:
    raise FileNotFoundError(f"Could not decode image at {path}")
  return frame


def bgr_to_mp_image(frame_bgr: np.ndarray) -> Image:
  import cv2

  frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
  return Image(image_format=ImageFormat.SRGB, data=frame_rgb)


def ensure_parent(path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
