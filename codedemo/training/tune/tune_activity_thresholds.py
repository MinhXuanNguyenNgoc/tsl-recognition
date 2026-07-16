from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from training.common.io_utils import read_json, write_json
from training.config import create_default_config


@dataclass(slots=True)
class ActivityConfig:
    start_threshold: float
    stop_threshold: float
    end_hold_frames: int
    hand_visibility_weight: float
    quality_weight: float
    min_hand_landmarks: int


@dataclass(slots=True)
class FeatureFrame:
    left_hand_count: int
    motion_total: float
    quality_score: float
    right_hand_count: int
    segment_id: str | None
    timestamp_ms: int


def _coerce_feature_frame(frame: dict[str, Any]) -> FeatureFrame:
    counts = frame.get("counts") if isinstance(frame.get("counts"), dict) else {}
    motion = frame.get("motion") if isinstance(frame.get("motion"), dict) else {}
    quality = frame.get("quality") if isinstance(frame.get("quality"), dict) else {}
    segment_id = frame.get("segmentId")
    return FeatureFrame(
        left_hand_count=int(counts.get("leftHandCount", 0)),
        motion_total=float(motion.get("total", 0.0)),
        quality_score=float(quality.get("score", 0.0)),
        right_hand_count=int(counts.get("rightHandCount", 0)),
        segment_id=str(segment_id) if segment_id else None,
        timestamp_ms=int(frame.get("timestampMs", 0)),
    )


def load_session_feature_frames(path: Path) -> list[FeatureFrame]:
    payload = read_json(path)
    feature_frames = payload.get("feature_frames")
    if not isinstance(feature_frames, list) or not feature_frames:
        raise ValueError(f"{path} does not contain a non-empty feature_frames array.")
    return [_coerce_feature_frame(frame) for frame in feature_frames if isinstance(frame, dict)]


def replay_activity_detector(
    feature_frames: list[FeatureFrame],
    config: ActivityConfig,
) -> dict[str, Any]:
    state = "idle"
    current_segment_start = -1
    idle_frames = 0
    predictions: list[bool] = []
    predicted_segments: list[dict[str, int]] = []

    for index, frame in enumerate(feature_frames):
        visible_hands = (
            (1 if frame.left_hand_count >= config.min_hand_landmarks else 0)
            + (1 if frame.right_hand_count >= config.min_hand_landmarks else 0)
        )
        activity_score = (
            frame.motion_total
            + visible_hands * config.hand_visibility_weight
            + frame.quality_score * config.quality_weight
        )
        should_start = activity_score >= config.start_threshold
        should_continue = activity_score >= config.stop_threshold

        if state == "idle" and should_start:
            state = "signing"
            current_segment_start = index
            idle_frames = 0

        is_signing = state == "signing"
        predictions.append(is_signing)

        if state == "signing":
            if should_continue:
                idle_frames = 0
            else:
                idle_frames += 1

            if idle_frames >= config.end_hold_frames:
                predicted_segments.append(
                    {
                        "start": current_segment_start,
                        "end": index,
                    }
                )
                state = "idle"
                current_segment_start = -1
                idle_frames = 0

    if state == "signing" and current_segment_start >= 0:
        predicted_segments.append(
            {
                "start": current_segment_start,
                "end": len(feature_frames) - 1,
            }
        )

    return {
        "predictions": predictions,
        "predicted_segments": predicted_segments,
    }


def extract_truth(feature_frames: list[FeatureFrame]) -> dict[str, Any]:
    truth_labels: list[bool] = []
    segments: list[dict[str, int]] = []
    current_segment_id: str | None = None
    current_start = -1

    for index, frame in enumerate(feature_frames):
        is_signing = bool(frame.segment_id)
        truth_labels.append(is_signing)

        if frame.segment_id and current_segment_id is None:
            current_segment_id = frame.segment_id
            current_start = index
        elif frame.segment_id != current_segment_id:
            if current_segment_id is not None:
                segments.append(
                    {
                        "segment_id": current_segment_id,
                        "start": current_start,
                        "end": index - 1,
                    }
                )
            current_segment_id = frame.segment_id
            current_start = index if frame.segment_id else -1

    if current_segment_id is not None:
        segments.append(
            {
                "segment_id": current_segment_id,
                "start": current_start,
                "end": len(feature_frames) - 1,
            }
        )

    return {
        "truth_labels": truth_labels,
        "truth_segments": segments,
    }


def score_activity_config(
    feature_frames: list[FeatureFrame],
    config: ActivityConfig,
) -> dict[str, Any]:
    truth = extract_truth(feature_frames)
    replay = replay_activity_detector(feature_frames, config)
    predictions = replay["predictions"]
    truth_labels = truth["truth_labels"]

    tp = sum(int(pred and truth) for pred, truth in zip(predictions, truth_labels, strict=False))
    fp = sum(int(pred and not truth) for pred, truth in zip(predictions, truth_labels, strict=False))
    fn = sum(int((not pred) and truth) for pred, truth in zip(predictions, truth_labels, strict=False))
    precision = 0.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    predicted_count = len(replay["predicted_segments"])
    truth_count = len(truth["truth_segments"])
    segment_count_error = abs(predicted_count - truth_count)
    boundary_score = 1.0 / (1.0 + segment_count_error)

    return {
        "boundary_score": boundary_score,
        "f1": f1,
        "fn": fn,
        "fp": fp,
        "precision": precision,
        "predicted_segment_count": predicted_count,
        "recall": recall,
        "tp": tp,
        "truth_segment_count": truth_count,
    }


def _candidate_grid() -> dict[str, list[Any]]:
    return {
        "start_threshold": [0.16, 0.2, 0.22, 0.26, 0.3],
        "stop_threshold": [0.08, 0.1, 0.12, 0.14, 0.18],
        "end_hold_frames": [6, 8, 10, 12],
    }


def tune_activity_thresholds(
    session_paths: list[Path],
    *,
    hand_visibility_weight: float = 0.04,
    quality_weight: float = 0.08,
    min_hand_landmarks: int = 8,
) -> dict[str, Any]:
    all_feature_frames: list[FeatureFrame] = []
    for path in session_paths:
        all_feature_frames.extend(load_session_feature_frames(path))

    if not all_feature_frames:
        raise ValueError("No feature frames were loaded from the provided session artifacts.")

    best_result: dict[str, Any] | None = None
    evaluations: list[dict[str, Any]] = []
    grid = _candidate_grid()

    for start_threshold, stop_threshold, end_hold_frames in product(
        grid["start_threshold"],
        grid["stop_threshold"],
        grid["end_hold_frames"],
    ):
        if stop_threshold > start_threshold:
            continue
        config = ActivityConfig(
            start_threshold=float(start_threshold),
            stop_threshold=float(stop_threshold),
            end_hold_frames=int(end_hold_frames),
            hand_visibility_weight=float(hand_visibility_weight),
            quality_weight=float(quality_weight),
            min_hand_landmarks=int(min_hand_landmarks),
        )
        metrics = score_activity_config(all_feature_frames, config)
        evaluation = {
            "config": {
                "startThreshold": config.start_threshold,
                "stopThreshold": config.stop_threshold,
                "endHoldFrames": config.end_hold_frames,
                "handVisibilityWeight": config.hand_visibility_weight,
                "qualityWeight": config.quality_weight,
                "minHandLandmarks": config.min_hand_landmarks,
            },
            "metrics": metrics,
        }
        evaluations.append(evaluation)
        ranking_key = (
            metrics["f1"],
            metrics["boundary_score"],
            -metrics["fp"],
            -metrics["fn"],
        )
        if best_result is None or ranking_key > (
            best_result["metrics"]["f1"],
            best_result["metrics"]["boundary_score"],
            -best_result["metrics"]["fp"],
            -best_result["metrics"]["fn"],
        ):
            best_result = evaluation

    assert best_result is not None
    return {
        "best": best_result,
        "evaluations": evaluations,
        "session_count": len(session_paths),
        "total_frames": len(all_feature_frames),
    }


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune holistic-live activity thresholds from exported session artifacts."
    )
    parser.add_argument(
        "--session",
        action="append",
        default=[],
        help="Path to a session artifact JSON. Repeat for multiple sessions.",
    )
    parser.add_argument(
        "--session-dir",
        help="Directory containing exported session JSON artifacts.",
    )
    parser.add_argument(
        "--output",
        help="Where to write the tuning report. Defaults to training/artifacts/model/activity_tuning_report.json.",
    )
    return parser


def _resolve_session_paths(args, output_default: Path) -> tuple[list[Path], Path]:
    session_paths = [Path(item).resolve() for item in args.session]
    if args.session_dir:
        session_dir = Path(args.session_dir).resolve()
        session_paths.extend(sorted(session_dir.glob("*session*.json")))
    session_paths = sorted({path for path in session_paths if path.exists()})
    output_path = Path(args.output).resolve() if args.output else output_default
    return session_paths, output_path


def main() -> int:
    config = create_default_config()
    parser = _create_parser()
    args = parser.parse_args()
    output_default = config.paths.model_output_dir / "activity_tuning_report.json"
    session_paths, output_path = _resolve_session_paths(args, output_default)
    if not session_paths:
        print("No session artifacts were provided. Use --session or --session-dir.")
        return 1

    try:
        report = tune_activity_thresholds(session_paths)
    except (ValueError, KeyError, TypeError) as error:
        print(error)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, report)
    best = report["best"]
    print("Best activity configuration")
    print(best["config"])
    print(best["metrics"])
    print(f"Wrote activity tuning report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
