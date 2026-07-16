from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from server.api.schemas import RecognitionRequest, SchemaError
from server.services.inference_service import InferenceService
from server.services.model_inference_service import RequestCompatibilityError
from server.services.service_factory import create_inference_service


@dataclass(slots=True)
class ApiResult:
    body: dict[str, Any]
    status: HTTPStatus


def create_default_inference_service() -> InferenceService:
    return create_inference_service()


def handle_recognize_request(
    payload: Any, service: InferenceService | None = None
) -> ApiResult:
    try:
        request = RecognitionRequest.from_dict(payload)
    except SchemaError as exc:
        return ApiResult(
            body={"error": str(exc)},
            status=HTTPStatus.BAD_REQUEST,
        )

    inference_service = service or create_default_inference_service()
    try:
        response = inference_service.recognize(request)
    except RequestCompatibilityError as exc:
        return ApiResult(
            body={"error": str(exc)},
            status=HTTPStatus.BAD_REQUEST,
        )
    return ApiResult(
        body=response.to_dict(),
        status=HTTPStatus.OK,
    )
