from __future__ import annotations

from functools import lru_cache

from server.config import RecognitionBackendConfig
from server.services.inference_service import InferenceService
from server.services.model_inference_service import ModelInferenceService, ModelLoadError
from server.services.stub_inference_service import StubInferenceService


@lru_cache(maxsize=1)
def create_inference_service() -> InferenceService:
    config = RecognitionBackendConfig.from_env()

    if config.mode == "stub":
        return StubInferenceService()

    if config.mode == "model":
        return ModelInferenceService.from_paths(
            model_path=config.model_path,
            labels_path=config.labels_path,
            top_k=config.top_k,
        )

    if config.mode == "auto":
        try:
            return ModelInferenceService.from_paths(
                model_path=config.model_path,
                labels_path=config.labels_path,
                top_k=config.top_k,
            )
        except ModelLoadError:
            return StubInferenceService()

    raise ValueError(
        f"Unsupported HOLISTIC_RECOGNIZER_MODE: {config.mode}. Use stub, model, or auto."
    )
