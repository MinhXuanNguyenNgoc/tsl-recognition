from __future__ import annotations

from typing import Protocol

from server.api.schemas import RecognitionRequest, RecognitionResponse


class InferenceService(Protocol):
    """Contract for pluggable recognition backends."""

    def recognize(self, request: RecognitionRequest) -> RecognitionResponse:
        """Run inference for one feature window or segment."""
