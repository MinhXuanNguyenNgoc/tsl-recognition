"""Training tests for the temporal classifier."""

import tempfile
import unittest
from pathlib import Path

from training.common.io_utils import read_json, write_json
from training.config import create_default_config
from training.train.train_tsl_classifier import load_trained_artifact, predict_probabilities, train_classifier


class TrainTemporalClassifierTest(unittest.TestCase):

  def test_train_classifier_emits_last_mean_max_artifact(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = Path(tmp_dir)
      config = create_default_config(root=root)
      config.paths.model_output_dir.mkdir(parents=True, exist_ok=True)
      config.paths.feature_dataset.parent.mkdir(parents=True, exist_ok=True)
      dataset = {
          "feature_dimension": 2,
          "labels": ["A", "B"],
          "samples": [
              {"split": "train", "label_index": 0, "frames": 2, "data": [1.0, 0.0, 1.0, 0.0]},
              {"split": "train", "label_index": 1, "frames": 2, "data": [0.0, 1.0, 0.0, 1.0]},
              {"split": "val", "label_index": 0, "frames": 2, "data": [1.0, 0.0, 1.0, 0.0]},
              {"split": "val", "label_index": 1, "frames": 2, "data": [0.0, 1.0, 0.0, 1.0]},
          ],
      }
      write_json(config.paths.feature_dataset, dataset)
      artifact = train_classifier(config)
      self.assertEqual(artifact["temporal_summary_mode"], "last_mean_max")
      self.assertEqual(len(artifact["weights"]["output_weights"]), config.training_hidden_size * 3)

      saved = read_json(config.paths.model_output_dir / "model_artifact.json")
      loaded = load_trained_artifact(config.paths.model_output_dir / "model_artifact.json")
      self.assertEqual(saved["temporal_summary_mode"], "last_mean_max")
      self.assertEqual(loaded.temporal_summary_mode, "last_mean_max")

  def test_predict_probabilities_matches_label_count(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = Path(tmp_dir)
      config = create_default_config(root=root)
      config.paths.model_output_dir.mkdir(parents=True, exist_ok=True)
      config.paths.feature_dataset.parent.mkdir(parents=True, exist_ok=True)
      dataset = {
          "feature_dimension": 2,
          "labels": ["A", "B"],
          "samples": [
              {"split": "train", "label_index": 0, "frames": 2, "data": [1.0, 0.0, 1.0, 0.0]},
              {"split": "train", "label_index": 1, "frames": 2, "data": [0.0, 1.0, 0.0, 1.0]},
          ],
      }
      write_json(config.paths.feature_dataset, dataset)
      train_classifier(config)
      artifact = load_trained_artifact(config.paths.model_output_dir / "model_artifact.json")
      import numpy as np
      sample = np.asarray([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float64)
      probabilities = predict_probabilities(sample, artifact)
      self.assertEqual(probabilities.shape, (1, 2))


if __name__ == "__main__":
  unittest.main()
