"""Normalized data model for holistic outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class NormalizedPoint:
  x: float
  y: float
  z: float
  visibility: Optional[float] = None


@dataclass(frozen=True)
class WorldPoint:
  x: float
  y: float
  z: float
  visibility: Optional[float] = None


@dataclass(frozen=True)
class BlendshapeScore:
  category_name: str
  score: float
  display_name: Optional[str] = None
  index: Optional[int] = None


@dataclass(frozen=True)
class HolisticFrameResult:
  timestamp_ms: int
  width: int
  height: int
  face_landmarks: list[NormalizedPoint]
  pose_landmarks: list[NormalizedPoint]
  pose_world_landmarks: list[WorldPoint]
  left_hand_landmarks: list[NormalizedPoint]
  left_hand_world_landmarks: list[WorldPoint]
  right_hand_landmarks: list[NormalizedPoint]
  right_hand_world_landmarks: list[WorldPoint]
  face_blendshapes: list[BlendshapeScore]
  segmentation_mask_present: bool = False

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)
