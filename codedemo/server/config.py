from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class RecognitionBackendConfig:
    mode: str
    model_path: Path | None
    labels_path: Path | None
    top_k: int

    @classmethod
    def from_env(cls) -> "RecognitionBackendConfig":
        model_path = _read_optional_path("HOLISTIC_MODEL_PATH")
        labels_path = _read_optional_path("HOLISTIC_LABELS_PATH")
        return cls(
            mode=os.environ.get("HOLISTIC_RECOGNIZER_MODE", "auto").strip().lower(),
            model_path=model_path,
            labels_path=labels_path,
            top_k=int(os.environ.get("HOLISTIC_TOP_K", "3")),
        )


def _read_optional_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()
