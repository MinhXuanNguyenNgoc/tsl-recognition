"""Model artifact contract tests for holistic-live backend."""

import json
import tempfile
import unittest
from pathlib import Path

from server.services.model_inference_service import (
    ModelInferenceService,
    ModelLoadError,
    load_labels,
    validate_json_rnn_export,
    validate_model_session,
)


class _FakeMeta:

  def __init__(self, name, shape):
    self.name = name
    self.shape = shape


class _FakeSession:

  def __init__(self, input_shape, output_shape):
    self._inputs = [_FakeMeta("input", input_shape)]
    self._outputs = [_FakeMeta("output", output_shape)]

  def get_inputs(self):
    return self._inputs

  def get_outputs(self):
    return self._outputs


class ModelArtifactTest(unittest.TestCase):

  def test_load_labels_supports_text_file(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      labels_path = Path(tmp_dir) / "labels.txt"
      labels_path.write_text("HELLO\nTHANK_YOU\n", encoding="utf-8")
      labels = load_labels(labels_path)
    self.assertEqual(labels, ["HELLO", "THANK_YOU"])

  def test_load_labels_supports_json_file(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      labels_path = Path(tmp_dir) / "labels.json"
      labels_path.write_text(json.dumps(["HELLO", "THANK_YOU"]), encoding="utf-8")
      labels = load_labels(labels_path)
    self.assertEqual(labels, ["HELLO", "THANK_YOU"])

  def test_validate_model_session_accepts_supported_shapes(self):
    session = _FakeSession([1, "frames", "feature_dim"], [1, 2])
    info = validate_model_session(session, ["HELLO", "THANK_YOU"], top_k=2)
    self.assertEqual(info.input_name, "input")
    self.assertEqual(info.output_name, "output")
    self.assertEqual(info.label_count, 2)

  def test_validate_model_session_rejects_bad_input_rank(self):
    session = _FakeSession([1, "feature_dim"], [1, 2])
    with self.assertRaises(ModelLoadError):
      validate_model_session(session, ["HELLO", "THANK_YOU"])

  def test_validate_model_session_rejects_label_count_mismatch(self):
    session = _FakeSession([1, "frames", "feature_dim"], [1, 3])
    with self.assertRaises(ModelLoadError):
      validate_model_session(session, ["HELLO", "THANK_YOU"])

  def test_validate_json_rnn_export_accepts_matching_shapes(self):
    payload = {
        "model_type": "temporal-rnn-classifier",
        "feature_dimension": 3,
        "input_frames": 4,
        "hidden_size": 2,
        "temporal_summary_mode": "last_mean_max",
        "labels": ["HELLO", "THANK_YOU"],
        "normalization": {
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
        "preprocessing": {
            "feature_contract_version": "holistic-live.v1",
            "feature_dimension": 3,
            "normalization": "signer-torso-relative",
            "sequence_resampling": "linear",
            "source": "training/export",
        },
        "weights": {
            "input_weights": [[0.1, 0.2], [0.0, 0.1], [0.3, 0.4]],
            "hidden_weights": [[0.1, 0.0], [0.0, 0.1]],
            "hidden_bias": [0.0, 0.0],
            "output_weights": [
                [0.2, -0.2],
                [0.1, -0.1],
                [0.2, -0.2],
                [0.1, -0.1],
                [0.2, -0.2],
                [0.1, -0.1],
            ],
            "output_bias": [0.0, 0.0],
        },
    }
    artifact, info = validate_json_rnn_export(payload, labels=["HELLO", "THANK_YOU"])
    self.assertEqual(artifact.feature_dimension, 3)
    self.assertEqual(info.model_format, "json-rnn")
    self.assertEqual(info.output_shape, [1, 2])
    self.assertEqual(info.preprocessing["feature_contract_version"], "holistic-live.v1")

  def test_validate_json_rnn_export_requires_preprocessing(self):
    payload = {
        "model_type": "temporal-rnn-classifier",
        "feature_dimension": 3,
        "input_frames": 4,
        "hidden_size": 2,
        "labels": ["HELLO", "THANK_YOU"],
        "normalization": {
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
        "weights": {
            "input_weights": [[0.1, 0.2], [0.0, 0.1], [0.3, 0.4]],
            "hidden_weights": [[0.1, 0.0], [0.0, 0.1]],
            "hidden_bias": [0.0, 0.0],
            "output_weights": [[0.2, -0.2], [0.1, -0.1]],
            "output_bias": [0.0, 0.0],
        },
    }
    with self.assertRaises(ModelLoadError):
      validate_json_rnn_export(payload, labels=["HELLO", "THANK_YOU"])

  def test_model_inference_service_loads_json_export_from_path(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      model_path = Path(tmp_dir) / "recognition_model.json"
      labels_path = Path(tmp_dir) / "labels.txt"
      model_path.write_text(
          json.dumps(
              {
                  "model_type": "temporal-rnn-classifier",
                  "feature_dimension": 2,
                  "input_frames": 2,
                  "hidden_size": 2,
                  "temporal_summary_mode": "last_mean_max",
                  "labels": ["HELLO", "THANK_YOU"],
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
                      "input_weights": [[0.5, -0.5], [0.5, -0.5]],
                      "hidden_weights": [[0.0, 0.0], [0.0, 0.0]],
                      "hidden_bias": [0.0, 0.0],
                      "output_weights": [
                          [1.0, -1.0],
                          [-1.0, 1.0],
                          [1.0, -1.0],
                          [-1.0, 1.0],
                          [1.0, -1.0],
                          [-1.0, 1.0],
                      ],
                      "output_bias": [0.0, 0.0],
                  },
              }
          ),
          encoding="utf-8",
      )
      labels_path.write_text("HELLO\nTHANK_YOU\n", encoding="utf-8")
      service = ModelInferenceService.from_paths(model_path, labels_path, top_k=2)
    self.assertEqual(service.artifact_info.model_format, "json-rnn")
    self.assertEqual(
        service.artifact_info.preprocessing["feature_contract_version"],
        "holistic-live.v1",
    )


if __name__ == "__main__":
  unittest.main()
