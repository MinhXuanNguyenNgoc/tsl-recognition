"""Activity-threshold tuning tests for exported session artifacts."""

import json
import tempfile
import unittest
from pathlib import Path

from training.tune.tune_activity_thresholds import (
    extract_truth,
    load_session_feature_frames,
    replay_activity_detector,
    score_activity_config,
    tune_activity_thresholds,
    ActivityConfig,
)


def _frame(
    *,
    timestamp_ms: int,
    motion_total: float,
    left_hand_count: int,
    right_hand_count: int,
    quality_score: float,
    segment_id: str | None,
):
  return {
      "timestampMs": timestamp_ms,
      "motion": {
          "total": motion_total,
      },
      "counts": {
          "leftHandCount": left_hand_count,
          "rightHandCount": right_hand_count,
      },
      "quality": {
          "score": quality_score,
      },
      "segmentId": segment_id,
  }


class TuneActivityThresholdsTest(unittest.TestCase):

  def test_load_session_feature_frames_reads_feature_frames(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      path = Path(tmp_dir) / "session.json"
      path.write_text(
          json.dumps(
              {
                  "feature_frames": [
                      _frame(
                          timestamp_ms=1000,
                          motion_total=0.1,
                          left_hand_count=0,
                          right_hand_count=0,
                          quality_score=0.2,
                          segment_id=None,
                      )
                  ]
              }
          ),
          encoding="utf-8",
      )
      frames = load_session_feature_frames(path)
    self.assertEqual(len(frames), 1)
    self.assertEqual(frames[0].timestamp_ms, 1000)

  def test_extract_truth_builds_truth_segments(self):
    frames = [
        load_session_feature_frames_from_payload(
            [
                _frame(timestamp_ms=0, motion_total=0.0, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
                _frame(timestamp_ms=33, motion_total=0.4, left_hand_count=12, right_hand_count=11, quality_score=0.8, segment_id="segment-1"),
                _frame(timestamp_ms=66, motion_total=0.5, left_hand_count=12, right_hand_count=11, quality_score=0.8, segment_id="segment-1"),
                _frame(timestamp_ms=99, motion_total=0.0, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
            ]
        )
    ][0]
    truth = extract_truth(frames)
    self.assertEqual(len(truth["truth_segments"]), 1)
    self.assertEqual(truth["truth_segments"][0]["start"], 1)
    self.assertEqual(truth["truth_segments"][0]["end"], 2)

  def test_replay_and_score_activity_config(self):
    frames = load_session_feature_frames_from_payload(
        [
            _frame(timestamp_ms=0, motion_total=0.01, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
            _frame(timestamp_ms=33, motion_total=0.35, left_hand_count=12, right_hand_count=12, quality_score=0.8, segment_id="segment-1"),
            _frame(timestamp_ms=66, motion_total=0.36, left_hand_count=12, right_hand_count=12, quality_score=0.8, segment_id="segment-1"),
            _frame(timestamp_ms=99, motion_total=0.05, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
            _frame(timestamp_ms=132, motion_total=0.02, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
        ]
    )
    config = ActivityConfig(
        start_threshold=0.22,
        stop_threshold=0.14,
        end_hold_frames=2,
        hand_visibility_weight=0.04,
        quality_weight=0.08,
        min_hand_landmarks=8,
    )
    replay = replay_activity_detector(frames, config)
    metrics = score_activity_config(frames, config)
    self.assertTrue(any(replay["predictions"]))
    self.assertGreater(metrics["f1"], 0.5)

  def test_tune_activity_thresholds_returns_best_config(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      path = Path(tmp_dir) / "session.json"
      path.write_text(
          json.dumps(
              {
                  "feature_frames": [
                      _frame(timestamp_ms=0, motion_total=0.01, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
                      _frame(timestamp_ms=33, motion_total=0.35, left_hand_count=12, right_hand_count=12, quality_score=0.8, segment_id="segment-1"),
                      _frame(timestamp_ms=66, motion_total=0.36, left_hand_count=12, right_hand_count=12, quality_score=0.8, segment_id="segment-1"),
                      _frame(timestamp_ms=99, motion_total=0.05, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
                      _frame(timestamp_ms=132, motion_total=0.02, left_hand_count=0, right_hand_count=0, quality_score=0.1, segment_id=None),
                  ]
              }
          ),
          encoding="utf-8",
      )
      report = tune_activity_thresholds([path])
    self.assertEqual(report["session_count"], 1)
    self.assertIn("best", report)
    self.assertIn("config", report["best"])
    self.assertIn("metrics", report["best"])


def load_session_feature_frames_from_payload(items):
  with tempfile.TemporaryDirectory() as tmp_dir:
    path = Path(tmp_dir) / "session.json"
    path.write_text(json.dumps({"feature_frames": items}), encoding="utf-8")
    return load_session_feature_frames(path)


if __name__ == "__main__":
  unittest.main()
