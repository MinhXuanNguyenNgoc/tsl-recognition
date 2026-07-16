from __future__ import annotations

from typing import Iterable

import numpy as np

from server.api.schemas import GlossToken, RecognitionAlternative


def decode_top_k(
    probabilities: np.ndarray,
    labels: Iterable[str],
    top_k: int = 3,
) -> tuple[list[GlossToken], list[RecognitionAlternative]]:
    label_list = list(labels)
    scores = np.asarray(probabilities, dtype=np.float32)
    if scores.ndim != 1:
        raise ValueError("decode_top_k expects a 1D probability vector.")

    k = max(1, min(top_k, scores.shape[0]))
    top_indices = np.argsort(scores)[::-1][:k]
    gloss_tokens = [
        GlossToken(
            token=label_list[index] if index < len(label_list) else f"CLASS_{index}",
            score=float(scores[index]),
        )
        for index in top_indices
    ]
    alternatives = [
        RecognitionAlternative(text=token.token, confidence=token.score)
        for token in gloss_tokens[1:]
    ]
    return gloss_tokens, alternatives
