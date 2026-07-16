"""Configuration for the holistic MVP example."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class HolisticPreset:
  name: str
  min_face_detection_confidence: float
  min_face_suppression_threshold: float
  min_face_landmarks_confidence: float
  min_pose_detection_confidence: float
  min_pose_suppression_threshold: float
  min_pose_landmarks_confidence: float
  min_hand_landmarks_confidence: float


PRESETS = {
    "balanced": HolisticPreset(
        name="balanced",
        min_face_detection_confidence=0.5,
        min_face_suppression_threshold=0.3,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_suppression_threshold=0.3,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    ),
    "speed": HolisticPreset(
        name="speed",
        min_face_detection_confidence=0.45,
        min_face_suppression_threshold=0.3,
        min_face_landmarks_confidence=0.45,
        min_pose_detection_confidence=0.45,
        min_pose_suppression_threshold=0.3,
        min_pose_landmarks_confidence=0.45,
        min_hand_landmarks_confidence=0.45,
    ),
    "quality": HolisticPreset(
        name="quality",
        min_face_detection_confidence=0.6,
        min_face_suppression_threshold=0.3,
        min_face_landmarks_confidence=0.6,
        min_pose_detection_confidence=0.6,
        min_pose_suppression_threshold=0.3,
        min_pose_landmarks_confidence=0.6,
        min_hand_landmarks_confidence=0.6,
    ),
}


@dataclass(frozen=True)
class AppConfig:
  model_path: Path
  input_path: Optional[Path] = None
  output_path: Optional[Path] = None
  json_path: Optional[Path] = None
  camera_id: int = 0
  preset: str = "balanced"
  enable_segmentation: bool = False
  output_face_blendshapes: bool = False
  show_fps: bool = False

  @property
  def thresholds(self) -> HolisticPreset:
    return PRESETS[self.preset]


def resolve_preset(name: str) -> HolisticPreset:
  try:
    return PRESETS[name]
  except KeyError as exc:
    raise ValueError(
        f"Unknown preset {name!r}. Available presets: {', '.join(PRESETS)}"
    ) from exc
