"""Export helpers for holistic MVP outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .io_utils import ensure_parent
from .schema import HolisticFrameResult


def write_json(path: Path, result: HolisticFrameResult) -> None:
  ensure_parent(path)
  path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")


def write_image(path: Path, frame_bgr: np.ndarray) -> None:
  import cv2

  ensure_parent(path)
  if not cv2.imwrite(str(path), frame_bgr):
    raise RuntimeError(f"Failed to write image to {path}")
