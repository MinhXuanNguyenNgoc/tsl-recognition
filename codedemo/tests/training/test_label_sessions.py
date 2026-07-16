"""Labeling workflow tests for exported holistic-live artifacts."""

import json
import tempfile
import unittest
from pathlib import Path

from training.tools.label_sessions import label_exported_artifact


def _feature_frame(frame_id: int, segment_id: str, timestamp_ms: int, dimension: int) -> dict[str, object]:
  return {
      "frameId": frame_id,
      "timestampMs": timestamp_ms,
      "dimension": dimension,
      "segmentId": segment_id,
      "vector": [float(frame_id + offset) for offset in range(dimension)],
      "counts": {
          "leftHandCount": 21,
          "rightHandCount": 21,
      },
      "motion": {
          "total": 0.5,
      },
      "quality": {
          "score": 1.0,
      },
  }


class LabelSessionsTest(unittest.TestCase):

  def test_labels_single_window_and_updates_manifest(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = Path(tmp_dir)
      manifest_path = root / "training" / "datasets" / "manifest.json"
      output_dir = root / "training" / "datasets" / "captures"
      input_path = root / "window.json"
      input_path.write_text(
          json.dumps(
              {
                  "frames": 2,
                  "dimension": 3,
                  "data": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
              }
          ),
          encoding="utf-8",
      )

      samples = label_exported_artifact(
          input_path=input_path,
          signer_id="signer-a",
          split="train",
          gloss="HELLO",
          segment_labels={},
          manifest_path=manifest_path,
          output_dir=output_dir,
      )

      self.assertEqual(len(samples), 1)
      manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
      self.assertEqual(manifest["samples"][0]["gloss"], "HELLO")
      sample_path = manifest_path.parent / manifest["samples"][0]["source"]
      payload = json.loads(sample_path.read_text(encoding="utf-8"))
      self.assertEqual(payload["frames"], 2)
      self.assertEqual(payload["dimension"], 3)

  def test_splits_session_artifact_by_segment_labels(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = Path(tmp_dir)
      manifest_path = root / "training" / "datasets" / "manifest.json"
      output_dir = root / "training" / "datasets" / "captures"
      input_path = root / "session.json"
      input_path.write_text(
          json.dumps(
              {
                  "metadata": {
                      "sessionId": "session-1",
                  },
                  "recognition": {
                      "sessionId": "session-1",
                  },
                  "feature_frames": [
                      _feature_frame(1, "segment-1", 1000, 4),
                      _feature_frame(2, "segment-1", 1033, 4),
                      _feature_frame(3, "segment-2", 1066, 4),
                  ],
              }
          ),
          encoding="utf-8",
      )

      samples = label_exported_artifact(
          input_path=input_path,
          signer_id="signer-b",
          split="val",
          gloss=None,
          segment_labels={
              "segment-1": "HELLO",
              "segment-2": "THANK_YOU",
          },
          manifest_path=manifest_path,
          output_dir=output_dir,
      )

      self.assertEqual(len(samples), 2)
      manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
      self.assertEqual(len(manifest["samples"]), 2)
      glosses = sorted(item["gloss"] for item in manifest["samples"])
      self.assertEqual(glosses, ["HELLO", "THANK_YOU"])
      for item in manifest["samples"]:
        sample_path = manifest_path.parent / item["source"]
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        self.assertIn("feature_frames", payload)
        self.assertIn("features", payload)
        self.assertEqual(payload["metadata"]["gloss"], item["gloss"])


if __name__ == "__main__":
  unittest.main()
