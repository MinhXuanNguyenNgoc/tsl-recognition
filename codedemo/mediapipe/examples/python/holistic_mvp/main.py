"""CLI entrypoint for the holistic MVP."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import AppConfig, PRESETS, resolve_preset


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--model", required=True, type=Path, help="Path to a .task holistic model asset")
  parser.add_argument(
      "--preset",
      default="balanced",
      choices=sorted(PRESETS.keys()),
      help="Runtime preset for detection thresholds.",
  )
  parser.add_argument(
      "--enable-segmentation",
      action="store_true",
      help="Request segmentation mask output from the task.",
  )
  parser.add_argument(
      "--output-face-blendshapes",
      action="store_true",
      help="Request face blendshape output from the task.",
  )
  parser.add_argument(
      "--show-fps",
      action="store_true",
      help="Render frame rate diagnostics on supported modes.",
  )


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog="holistic_mvp",
      description="Run a desktop MVP around MediaPipe HolisticLandmarker.",
  )
  subparsers = parser.add_subparsers(dest="command", required=True)

  image_parser = subparsers.add_parser("image", help="Process a single image.")
  _add_common_flags(image_parser)
  image_parser.add_argument("--input", required=True, type=Path, help="Path to an input image.")
  image_parser.add_argument("--output", required=True, type=Path, help="Path to the annotated output image.")
  image_parser.add_argument("--json", type=Path, help="Optional path to JSON output.")

  video_parser = subparsers.add_parser("video", help="Process a video file.")
  _add_common_flags(video_parser)
  video_parser.add_argument("--input", required=True, type=Path, help="Path to an input video.")
  video_parser.add_argument("--output", type=Path, help="Optional path to an annotated output video.")
  video_parser.add_argument("--json", type=Path, help="Optional path to line-delimited JSON output.")

  camera_parser = subparsers.add_parser("camera", help="Run live webcam inference.")
  _add_common_flags(camera_parser)
  camera_parser.add_argument("--camera-id", default=0, type=int, help="OpenCV camera index.")

  return parser


def _config_from_args(args: argparse.Namespace) -> AppConfig:
  resolve_preset(args.preset)
  return AppConfig(
      model_path=args.model,
      input_path=getattr(args, "input", None),
      output_path=getattr(args, "output", None),
      json_path=getattr(args, "json", None),
      camera_id=getattr(args, "camera_id", 0),
      preset=args.preset,
      enable_segmentation=args.enable_segmentation,
      output_face_blendshapes=args.output_face_blendshapes,
      show_fps=args.show_fps,
  )


def run_image(config: AppConfig) -> int:
  from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
      VisionTaskRunningMode,
  )
  from .export import write_image, write_json
  from .io_utils import bgr_to_mp_image, read_bgr_image
  from .pipeline import HolisticPipeline
  from .renderer import draw_result

  if config.input_path is None or config.output_path is None:
    raise ValueError("Image mode requires both --input and --output.")
  frame_bgr = read_bgr_image(config.input_path)
  mp_image = bgr_to_mp_image(frame_bgr)
  with HolisticPipeline(config, VisionTaskRunningMode.IMAGE) as pipeline:
    result = pipeline.detect_image(mp_image)
  annotated = draw_result(frame_bgr, result)
  write_image(config.output_path, annotated)
  if config.json_path is not None:
    write_json(config.json_path, result)
  return 0


def run_video(config: AppConfig) -> int:
  import cv2
  from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
      VisionTaskRunningMode,
  )
  from .io_utils import bgr_to_mp_image
  from .pipeline import HolisticPipeline
  from .renderer import draw_result

  if config.input_path is None:
    raise ValueError("Video mode requires --input.")
  capture = cv2.VideoCapture(str(config.input_path))
  if not capture.isOpened():
    raise RuntimeError(f"Could not open video input {config.input_path}")
  writer = None
  fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
  width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
  height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
  if config.output_path is not None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(config.output_path), fourcc, fps, (width, height))
  with HolisticPipeline(config, VisionTaskRunningMode.VIDEO) as pipeline:
    frame_index = 0
    start = time.perf_counter()
    while True:
      ok, frame_bgr = capture.read()
      if not ok:
        break
      mp_image = bgr_to_mp_image(frame_bgr)
      timestamp_ms = int((frame_index / fps) * 1000)
      result = pipeline.detect_video_frame(mp_image, timestamp_ms)
      elapsed = time.perf_counter() - start
      overlay_fps = ((frame_index + 1) / elapsed) if elapsed > 0 else None
      annotated = draw_result(
          frame_bgr, result, show_fps=config.show_fps, fps=overlay_fps
      )
      if writer is not None:
        writer.write(annotated)
      frame_index += 1
  capture.release()
  if writer is not None:
    writer.release()
  return 0


def run_camera(config: AppConfig) -> int:
  import cv2
  from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
      VisionTaskRunningMode,
  )
  from .io_utils import bgr_to_mp_image
  from .pipeline import HolisticPipeline
  from .renderer import draw_result

  capture = cv2.VideoCapture(config.camera_id)
  if not capture.isOpened():
    raise RuntimeError(f"Could not open camera id {config.camera_id}")
  with HolisticPipeline(config, VisionTaskRunningMode.VIDEO) as pipeline:
    frame_index = 0
    start = time.perf_counter()
    while True:
      ok, frame_bgr = capture.read()
      if not ok:
        break
      timestamp_ms = int((time.perf_counter() - start) * 1000)
      mp_image = bgr_to_mp_image(frame_bgr)
      result = pipeline.detect_video_frame(mp_image, timestamp_ms)
      elapsed = time.perf_counter() - start
      overlay_fps = ((frame_index + 1) / elapsed) if elapsed > 0 else None
      annotated = draw_result(
          frame_bgr, result, show_fps=config.show_fps, fps=overlay_fps
      )
      cv2.imshow("MediaPipe Holistic MVP", annotated)
      frame_index += 1
      if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break
  capture.release()
  cv2.destroyAllWindows()
  return 0


def main(argv: list[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  config = _config_from_args(args)

  if args.command == "image":
    return run_image(config)
  if args.command == "video":
    return run_video(config)
  if args.command == "camera":
    return run_camera(config)
  parser.error(f"Unknown command {args.command!r}")
  return 2


if __name__ == "__main__":
  sys.exit(main())
