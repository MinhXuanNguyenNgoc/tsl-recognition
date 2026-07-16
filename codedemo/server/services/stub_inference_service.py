from __future__ import annotations

import numpy as np

from server.api.schemas import RecognitionRequest, RecognitionResponse
from server.services.gloss_decoder import decode_top_k
from server.services.inference_service import InferenceService
from server.services.language_service import GlossSequenceLanguageService


class StubInferenceService(InferenceService):
    """Deterministic placeholder recognizer used until a real model exists."""

    def __init__(self):
        self._labels = [
            "HELLO",
            "TODAY",
            "WEATHER",
            "HOT",
            "THANK_YOU",
            "YES",
            "NO",
            "UNKNOWN",
        ]
        self._language_service = GlossSequenceLanguageService()

    def recognize(self, request: RecognitionRequest) -> RecognitionResponse:
        quality = request.quality
        confidence = min(
            0.99,
            0.45
            + quality.left_hand_visible_ratio * 0.2
            + quality.right_hand_visible_ratio * 0.2
            + quality.face_visible_ratio * 0.15,
        )
        base_scores = [
            confidence,
            quality.face_visible_ratio * 0.35,
            quality.right_hand_visible_ratio * 0.3,
            quality.left_hand_visible_ratio * 0.25,
            max(0.0, 1.0 - quality.face_visible_ratio),
            quality.left_hand_visible_ratio * 0.7,
            quality.right_hand_visible_ratio * 0.6,
            0.1,
        ]
        total = sum(base_scores) or 1.0
        probabilities = np.asarray([score / total for score in base_scores], dtype=np.float32)
        gloss_tokens, alternatives = decode_top_k(
            probabilities=probabilities,
            labels=self._labels,
            top_k=3,
        )

        decoded = (
            self._language_service.render_partial(gloss_tokens)
            if request.partial
            else self._language_service.render_final(gloss_tokens)
        )

        return RecognitionResponse(
            segment_id=request.segment_id,
            partial=request.partial,
            text=decoded.text,
            draft_text=decoded.draft_text,
            gloss_text=decoded.gloss_text,
            decoder_mode=decoded.decoder_mode,
            confidence=confidence,
            gloss_tokens=gloss_tokens,
            alternatives=alternatives,
        )
