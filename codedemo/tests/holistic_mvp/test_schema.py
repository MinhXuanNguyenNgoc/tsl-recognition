"""Schema tests for the holistic MVP."""

import unittest

from mediapipe.examples.python.holistic_mvp.schema import HolisticFrameResult, NormalizedPoint


class SchemaTest(unittest.TestCase):

  def test_to_dict_round_trips_basic_fields(self):
    result = HolisticFrameResult(
        timestamp_ms=42,
        width=640,
        height=480,
        face_landmarks=[NormalizedPoint(x=0.1, y=0.2, z=0.3)],
        pose_landmarks=[],
        pose_world_landmarks=[],
        left_hand_landmarks=[],
        left_hand_world_landmarks=[],
        right_hand_landmarks=[],
        right_hand_world_landmarks=[],
        face_blendshapes=[],
        segmentation_mask_present=False,
    )
    payload = result.to_dict()
    self.assertEqual(payload["timestamp_ms"], 42)
    self.assertEqual(payload["face_landmarks"][0]["x"], 0.1)


if __name__ == "__main__":
  unittest.main()
