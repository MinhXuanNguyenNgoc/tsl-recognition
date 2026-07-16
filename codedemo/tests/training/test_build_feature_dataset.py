"""Training dataset ingestion tests for holistic-live exports."""

import json
import tempfile
import unittest
from pathlib import Path

from training.config import create_default_config
from training.preprocess.build_feature_dataset import build_feature_dataset


def _window_payload(*, frames, dimension, start=0, step=1):
  data = []
  value = 0.0
  for _ in range(frames):
    for _ in range(dimension):
      data.append(value)
      value += 1.0
  return {
      "frames": frames,
      "dimension": dimension,
      "data": data,
      "startTimestampMs": start,
      "endTimestampMs": start + (frames - 1) * step,
  }


def _feature_frames_payload(*, frames, dimension, start=1000, step=33):
  items = []
  value = 0.0
  for frame_index in range(frames):
    vector = []
    for _ in range(dimension):
      vector.append(value)
      value += 1.0
    items.append(
        {
            "frameId": frame_index,
            "timestampMs": start + frame_index * step,
            "dimension": dimension,
            "vector": vector,
        }
    )
  return {"feature_frames": items}


class BuildFeatureDatasetTest(unittest.TestCase):

  def _write_manifest(self, datasets_dir: Path, samples):
    manifest_path = datasets_dir / "manifest.json"
    payload = {"samples": samples}
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

  def test_ingests_flat_feature_window_payload(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      training_root = Path(tmp_dir) / "training"
      datasets_dir = training_root / "datasets"
      datasets_dir.mkdir(parents=True)
      source_path = datasets_dir / "sample-1.json"
      source_path.write_text(
          json.dumps(_window_payload(frames=10, dimension=196)),
          encoding="utf-8",
      )
      self._write_manifest(
          datasets_dir,
          [
              {
                  "sample_id": "sample-1",
                  "signer_id": "signer-a",
                  "gloss": "HELLO",
                  "source": "sample-1.json",
                  "split": "train",
              }
          ],
      )

      dataset = build_feature_dataset(create_default_config(root=training_root))

    self.assertEqual(dataset["labels"], ["HELLO"])
    sample = dataset["samples"][0]
    self.assertEqual(sample["frames"], 10)
    self.assertEqual(sample["dimension"], 196)
    self.assertEqual(len(sample["data"]), 10 * 196)

  def test_ingests_feature_frame_session_payload_and_pads_short_sequences(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      training_root = Path(tmp_dir) / "training"
      datasets_dir = training_root / "datasets"
      datasets_dir.mkdir(parents=True)
      source_path = datasets_dir / "sample-2.json"
      source_path.write_text(
          json.dumps(_feature_frames_payload(frames=3, dimension=196)),
          encoding="utf-8",
      )
      self._write_manifest(
          datasets_dir,
          [
              {
                  "sample_id": "sample-2",
                  "signer_id": "signer-b",
                  "gloss": "THANK_YOU",
                  "source": "sample-2.json",
                  "split": "train",
              }
          ],
      )

      dataset = build_feature_dataset(create_default_config(root=training_root))

    sample = dataset["samples"][0]
    self.assertEqual(sample["frames"], 8)
    self.assertEqual(len(sample["data"]), 8 * 196)
    last_real_row = sample["data"][2 * 196:3 * 196]
    first_padded_row = sample["data"][3 * 196:4 * 196]
    self.assertEqual(first_padded_row, last_real_row)

  def test_downsamples_long_sequences_to_max_frames(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      training_root = Path(tmp_dir) / "training"
      datasets_dir = training_root / "datasets"
      datasets_dir.mkdir(parents=True)
      source_path = datasets_dir / "sample-3.json"
      source_path.write_text(
          json.dumps(_window_payload(frames=80, dimension=196)),
          encoding="utf-8",
      )
      self._write_manifest(
          datasets_dir,
          [
              {
                  "sample_id": "sample-3",
                  "signer_id": "signer-c",
                  "gloss": "YES",
                  "source": "sample-3.json",
                  "split": "train",
              }
          ],
      )

      dataset = build_feature_dataset(create_default_config(root=training_root))

    sample = dataset["samples"][0]
    self.assertEqual(sample["frames"], 64)
    self.assertEqual(len(sample["data"]), 64 * 196)

  def test_rejects_dimension_mismatch(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      training_root = Path(tmp_dir) / "training"
      datasets_dir = training_root / "datasets"
      datasets_dir.mkdir(parents=True)
      source_path = datasets_dir / "bad.json"
      source_path.write_text(
          json.dumps(_window_payload(frames=10, dimension=12)),
          encoding="utf-8",
      )
      self._write_manifest(
          datasets_dir,
          [
              {
                  "sample_id": "sample-4",
                  "signer_id": "signer-d",
                  "gloss": "NO",
                  "source": "bad.json",
                  "split": "train",
              }
          ],
      )

      with self.assertRaisesRegex(ValueError, "expected 196"):
        build_feature_dataset(create_default_config(root=training_root))


if __name__ == "__main__":
  unittest.main()
