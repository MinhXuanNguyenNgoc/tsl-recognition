"""Backend API tests for holistic-live recognition."""

import os
import tempfile
import unittest
from http import HTTPStatus
from pathlib import Path
from unittest import mock

from server.api.recognize import handle_recognize_request
from server.api.schemas import RecognitionRequest, RecognitionResponse, SchemaError
from server.services.model_inference_service import RequestCompatibilityError
from server.services.service_factory import create_inference_service
from server.services.stub_inference_service import StubInferenceService


def _sample_payload(partial=True):
  return {
      "sessionId": "session-1",
      "segmentId": "segment-1",
      "startTimestampMs": 1000,
      "endTimestampMs": 1300,
      "fps": 24.5,
      "partial": partial,
      "features": {
          "frames": 2,
          "dimension": 3,
          "data": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
      },
      "quality": {
          "faceVisibleRatio": 0.9,
          "leftHandVisibleRatio": 0.8,
          "rightHandVisibleRatio": 0.85,
      },
      "preprocessing": {
          "featureContractVersion": "holistic-live.v1",
          "featureDimension": 3,
          "normalization": "signer-torso-relative",
          "sequenceResampling": "linear",
          "source": "web/holistic-live",
      },
  }


class _EchoService:

  def recognize(self, request: RecognitionRequest) -> RecognitionResponse:
    return RecognitionResponse(
        segment_id=request.segment_id,
        partial=request.partial,
        text=f"echo:{request.segment_id}",
        draft_text=f"draft:{request.segment_id}",
        gloss_text="HELLO",
        decoder_mode="test",
        confidence=0.77,
    )


class _CompatibilityErrorService:

  def recognize(self, request: RecognitionRequest) -> RecognitionResponse:
    raise RequestCompatibilityError("Request preprocessing does not match model artifact.")


class SchemaParsingTest(unittest.TestCase):

  def test_recognition_request_parses_valid_payload(self):
    request = RecognitionRequest.from_dict(_sample_payload())
    self.assertEqual(request.segment_id, "segment-1")
    self.assertEqual(request.features.frames, 2)
    self.assertEqual(len(request.features.data), 6)
    self.assertEqual(request.preprocessing.feature_contract_version, "holistic-live.v1")

  def test_recognition_request_rejects_bad_feature_shape(self):
    payload = _sample_payload()
    payload["features"]["data"] = [0.1, 0.2]
    with self.assertRaises(SchemaError):
      RecognitionRequest.from_dict(payload)


class RecognizeApiTest(unittest.TestCase):

  def test_handle_recognize_request_returns_400_for_invalid_payload(self):
    result = handle_recognize_request({"segmentId": "missing-fields"})
    self.assertEqual(result.status, HTTPStatus.BAD_REQUEST)
    self.assertIn("error", result.body)

  def test_handle_recognize_request_uses_injected_service(self):
    result = handle_recognize_request(_sample_payload(partial=False), service=_EchoService())
    self.assertEqual(result.status, HTTPStatus.OK)
    self.assertEqual(result.body["text"], "echo:segment-1")
    self.assertEqual(result.body["draft_text"], "draft:segment-1")
    self.assertEqual(result.body["gloss_text"], "HELLO")
    self.assertEqual(result.body["decoder_mode"], "test")
    self.assertFalse(result.body["partial"])

  def test_handle_recognize_request_defaults_to_stub_service(self):
    result = handle_recognize_request(_sample_payload(partial=True), service=StubInferenceService())
    self.assertEqual(result.status, HTTPStatus.OK)
    self.assertEqual(result.body["segment_id"], "segment-1")
    self.assertTrue(result.body["partial"])
    self.assertIn("Partial gloss:", result.body["text"])
    self.assertEqual(result.body["decoder_mode"], "gloss-only")
    self.assertIn("gloss_text", result.body)
    self.assertIn("draft_text", result.body)
    self.assertTrue(result.body["gloss_tokens"])
    self.assertIn("token", result.body["gloss_tokens"][0])

  def test_handle_recognize_request_stub_final_can_return_rule_rewrite(self):
    result = handle_recognize_request(_sample_payload(partial=False), service=StubInferenceService())
    self.assertEqual(result.status, HTTPStatus.OK)
    self.assertFalse(result.body["partial"])
    self.assertIn(result.body["decoder_mode"], ("gloss-only", "rule-rewrite"))
    if result.body["decoder_mode"] == "rule-rewrite":
      self.assertTrue(result.body["draft_text"])

  def test_handle_recognize_request_returns_400_for_preprocessing_mismatch(self):
    result = handle_recognize_request(
        _sample_payload(partial=True),
        service=_CompatibilityErrorService(),
    )
    self.assertEqual(result.status, HTTPStatus.BAD_REQUEST)
    self.assertIn("preprocessing", result.body["error"])


class ServiceFactoryTest(unittest.TestCase):

  def tearDown(self):
    create_inference_service.cache_clear()

  def test_stub_mode_returns_stub_service(self):
    with mock.patch.dict(os.environ, {"HOLISTIC_RECOGNIZER_MODE": "stub"}, clear=False):
      create_inference_service.cache_clear()
      service = create_inference_service()
    self.assertIsInstance(service, StubInferenceService)

  def test_auto_mode_falls_back_to_stub_without_model_paths(self):
    with mock.patch.dict(
        os.environ,
        {
            "HOLISTIC_RECOGNIZER_MODE": "auto",
            "HOLISTIC_MODEL_PATH": "",
            "HOLISTIC_LABELS_PATH": "",
        },
        clear=False,
    ):
      create_inference_service.cache_clear()
      service = create_inference_service()
    self.assertIsInstance(service, StubInferenceService)

  def test_model_mode_raises_when_model_path_is_missing(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      labels_path = Path(tmp_dir) / "labels.txt"
      labels_path.write_text("HELLO\nWORLD\n", encoding="utf-8")
      with mock.patch.dict(
          os.environ,
          {
              "HOLISTIC_RECOGNIZER_MODE": "model",
              "HOLISTIC_MODEL_PATH": str(Path(tmp_dir) / "missing.onnx"),
              "HOLISTIC_LABELS_PATH": str(labels_path),
          },
          clear=False,
      ):
        create_inference_service.cache_clear()
        with self.assertRaises(RuntimeError):
          create_inference_service()


if __name__ == "__main__":
  unittest.main()
