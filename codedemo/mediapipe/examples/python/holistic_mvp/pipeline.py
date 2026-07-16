"""HolisticLandmarker wrapper for the MVP application."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.vision.holistic_landmarker import (
    HolisticLandmarker,
    HolisticLandmarkerOptions,
)

from .config import AppConfig
from .schema import BlendshapeScore, HolisticFrameResult, NormalizedPoint, WorldPoint


def _normalized_point(landmark: object) -> NormalizedPoint:
  return NormalizedPoint(
      x=float(landmark.x),
      y=float(landmark.y),
      z=float(landmark.z),
      visibility=(
          float(landmark.visibility)
          if hasattr(landmark, "visibility")
          else None
      ),
  )


def _world_point(landmark: object) -> WorldPoint:
  return WorldPoint(
      x=float(landmark.x),
      y=float(landmark.y),
      z=float(landmark.z),
      visibility=(
          float(landmark.visibility)
          if hasattr(landmark, "visibility")
          else None
      ),
  )


class HolisticPipeline:
  """Small adapter that isolates the app from task API details."""

  def __init__(self, config: AppConfig, running_mode: VisionTaskRunningMode):
    self._config = config
    self._running_mode = running_mode
    self._landmarker = self._create_landmarker(config, running_mode)

  @staticmethod
  def _create_landmarker(
      config: AppConfig, running_mode: VisionTaskRunningMode
  ) -> HolisticLandmarker:
    model_path = Path(config.model_path)
    if not model_path.exists():
      raise FileNotFoundError(
          f"Holistic model asset was not found at {model_path}"
      )
    thresholds = config.thresholds
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=running_mode,
        min_face_detection_confidence=(
            thresholds.min_face_detection_confidence
        ),
        min_face_suppression_threshold=(
            thresholds.min_face_suppression_threshold
        ),
        min_face_landmarks_confidence=(
            thresholds.min_face_landmarks_confidence
        ),
        min_pose_detection_confidence=(
            thresholds.min_pose_detection_confidence
        ),
        min_pose_suppression_threshold=(
            thresholds.min_pose_suppression_threshold
        ),
        min_pose_landmarks_confidence=(
            thresholds.min_pose_landmarks_confidence
        ),
        min_hand_landmarks_confidence=(
            thresholds.min_hand_landmarks_confidence
        ),
        output_face_blendshapes=config.output_face_blendshapes,
        output_segmentation_mask=config.enable_segmentation,
    )
    return HolisticLandmarker.create_from_options(options)

  def detect_image(self, image: Image) -> HolisticFrameResult:
    return self._normalize_result(
        self._landmarker.detect(image), image.width, image.height, 0
    )

  def detect_video_frame(
      self, image: Image, timestamp_ms: int
  ) -> HolisticFrameResult:
    return self._normalize_result(
        self._landmarker.detect_for_video(image, timestamp_ms),
        image.width,
        image.height,
        timestamp_ms,
    )

  def close(self) -> None:
    self._landmarker.close()

  def __enter__(self) -> "HolisticPipeline":
    return self

  def __exit__(self, exc_type, exc_value, traceback) -> None:
    del exc_type, exc_value, traceback
    self.close()

  @staticmethod
  def _normalize_result(
      result: object, width: int, height: int, timestamp_ms: int
  ) -> HolisticFrameResult:
    face_blendshapes = []
    if getattr(result, "face_blendshapes", None):
      face_blendshapes = [
          BlendshapeScore(
              category_name=item.category_name,
              score=float(item.score),
              display_name=item.display_name,
              index=int(item.index) if item.index is not None else None,
          )
          for item in result.face_blendshapes
      ]
    return HolisticFrameResult(
        timestamp_ms=timestamp_ms,
        width=width,
        height=height,
        face_landmarks=[_normalized_point(p) for p in result.face_landmarks],
        pose_landmarks=[_normalized_point(p) for p in result.pose_landmarks],
        pose_world_landmarks=[
            _world_point(p) for p in result.pose_world_landmarks
        ],
        left_hand_landmarks=[
            _normalized_point(p) for p in result.left_hand_landmarks
        ],
        left_hand_world_landmarks=[
            _world_point(p) for p in result.left_hand_world_landmarks
        ],
        right_hand_landmarks=[
            _normalized_point(p) for p in result.right_hand_landmarks
        ],
        right_hand_world_landmarks=[
            _world_point(p) for p in result.right_hand_world_landmarks
        ],
        face_blendshapes=face_blendshapes,
        segmentation_mask_present=(
            getattr(result, "segmentation_mask", None) is not None
        ),
    )
