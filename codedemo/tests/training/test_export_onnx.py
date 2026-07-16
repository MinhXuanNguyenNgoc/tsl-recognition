"""Export tests for backend model bundles."""

import tempfile
import unittest
from pathlib import Path

from training.common.io_utils import read_json, write_json
from training.config import create_default_config
from training.export.export_onnx import export_model


class ExportOnnxTest(unittest.TestCase):

  def test_export_model_writes_json_bundle_and_manifest(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = Path(tmp_dir)
      config = create_default_config(root=root)
      config.paths.model_output_dir.mkdir(parents=True, exist_ok=True)
      artifact = {
          "model_type": "temporal-rnn-classifier",
          "feature_dimension": 2,
          "hidden_size": 2,
          "input_frames": 2,
          "labels": ["HELLO", "THANK_YOU"],
          "temporal_summary_mode": "last_mean_max",
          "normalization": {
              "mean": [0.0, 0.0],
              "std": [1.0, 1.0],
          },
          "preprocessing": {
              "feature_contract_version": "holistic-live.v1",
              "feature_dimension": 2,
              "normalization": "signer-torso-relative",
              "sequence_resampling": "linear",
              "source": "training/export",
          },
          "weights": {
              "input_weights": [[0.1, 0.2], [0.3, 0.4]],
              "hidden_weights": [[0.1, 0.0], [0.0, 0.1]],
              "hidden_bias": [0.0, 0.0],
              "output_weights": [
                  [0.1, -0.1],
                  [0.2, -0.2],
                  [0.1, -0.1],
                  [0.2, -0.2],
                  [0.1, -0.1],
                  [0.2, -0.2],
              ],
              "output_bias": [0.0, 0.0],
          },
      }
      write_json(config.paths.model_output_dir / "model_artifact.json", artifact)

      paths = export_model(config)

      self.assertTrue(Path(paths["model_path"]).exists())
      self.assertTrue(Path(paths["labels_path"]).exists())
      manifest = read_json(Path(paths["manifest_path"]))
      self.assertEqual(manifest["artifact_files"]["model_json"], "recognition_model.json")
      self.assertEqual(manifest["preferred_backend_runtime"], "json-rnn")
      self.assertFalse(manifest["onnx_export"]["available"])
      self.assertEqual(manifest["temporal_summary_mode"], "last_mean_max")


if __name__ == "__main__":
  unittest.main()
