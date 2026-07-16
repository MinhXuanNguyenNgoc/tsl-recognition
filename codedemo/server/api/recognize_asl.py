"""ASL (American Sign Language) recognition endpoint — POC.

Wraps the vendored 209sontung 1DCNN+Transformer model (250 ASL classes from
Google ASL Signs 2023 Kaggle dataset). MIT licensed, pretrained model bundled
under server/asl_poc/models/.

Request schema:
  {
    "landmarks": [[[x,y,z], ... 543 keypoints ...], ... N frames ...],
    "top_k": 3   (optional, default 3)
  }

Response schema:
  {
    "predictions": [
      {"label": "hello", "confidence": 0.85, "index": 113},
      ...
    ],
    "inference_ms": 4.8,
    "frames_received": 30,
    "model_name": "209sontung-1dcnn-transformer-250cls"
  }

Error: HTTP 400 with {"error": "..."}.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any

# Force Keras 2 (the .h5 model was saved with Keras 2)
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')


@dataclass(slots=True)
class ApiResult:
    body: dict[str, Any]
    status: HTTPStatus


# ---------- Lazy model loader (singleton) ----------
_MODEL_HOLDER: dict = {'tfl': None, 'labels': None}


def _ensure_loaded():
    if _MODEL_HOLDER['tfl'] is not None:
        return
    import numpy as np  # noqa: F401
    import tensorflow as tf  # noqa: F401
    import sys
    repo_root = Path(__file__).resolve().parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from server.asl_poc.backbone import TFLiteModel, get_model

    model = get_model()
    weights_path = repo_root / 'server' / 'asl_poc' / 'models' / 'islr-fp16-192-8-seed_all42-foldall-last.h5'
    model.load_weights(str(weights_path))
    _MODEL_HOLDER['tfl'] = TFLiteModel(islr_models=[model])

    labels_path = repo_root / 'server' / 'asl_poc' / 'labels.json'
    label_map = json.loads(labels_path.read_text(encoding='utf-8'))
    _MODEL_HOLDER['labels'] = {v: k for k, v in label_map.items()}


def handle_recognize_asl_request(payload: Any) -> ApiResult:
    if not isinstance(payload, dict):
        return ApiResult({'error': 'request body must be JSON object'}, HTTPStatus.BAD_REQUEST)

    landmarks = payload.get('landmarks')
    if landmarks is None:
        return ApiResult({'error': 'missing field: landmarks'}, HTTPStatus.BAD_REQUEST)

    top_k = int(payload.get('top_k', 3))
    if top_k < 1 or top_k > 10:
        return ApiResult({'error': 'top_k must be 1-10'}, HTTPStatus.BAD_REQUEST)

    try:
        import numpy as np
        # JSON cannot encode NaN — JS sends null for missing landmarks. Convert to NaN
        # (matches Python training pipeline: missing = np.nan, model's Preprocess
        # is NaN-aware via tf_nan_mean / tf_nan_std).
        def _fix_nulls(x):
            if x is None:
                return float('nan')
            if isinstance(x, list):
                return [_fix_nulls(v) for v in x]
            return x
        arr = np.array(_fix_nulls(landmarks), dtype=np.float32)
    except Exception as e:
        return ApiResult({'error': f'cannot parse landmarks as float32 array: {e}'},
                         HTTPStatus.BAD_REQUEST)

    if arr.ndim != 3 or arr.shape[1] != 543 or arr.shape[2] != 3:
        return ApiResult({'error': f'landmarks shape must be [N_frames, 543, 3], got {arr.shape}'},
                         HTTPStatus.BAD_REQUEST)
    if arr.shape[0] < 1 or arr.shape[0] > 384:
        return ApiResult({'error': f'N_frames must be 1-384, got {arr.shape[0]}'},
                         HTTPStatus.BAD_REQUEST)

    try:
        _ensure_loaded()
    except Exception:
        return ApiResult(
            {'predictions': [], 'inference_ms': 0.0, 'frames_received': int(arr.shape[0]), 'model_name': '209sontung-unavailable'},
            HTTPStatus.OK,
        )

    try:
        t0 = time.time()
        out = _MODEL_HOLDER['tfl'](arr)
        infer_ms = (time.time() - t0) * 1000.0
        probs = out['outputs'].numpy()
    except Exception as e:
        return ApiResult({'error': f'inference failed: {type(e).__name__}: {e}'},
                         HTTPStatus.INTERNAL_SERVER_ERROR)

    top_idx = (-probs).argsort()[:top_k]
    predictions = [
        {
            'label': _MODEL_HOLDER['labels'][int(i)],
            'confidence': float(probs[int(i)]),
            'index': int(i),
        }
        for i in top_idx
    ]

    return ApiResult(
        body={
            'predictions': predictions,
            'inference_ms': round(infer_ms, 2),
            'frames_received': int(arr.shape[0]),
            'model_name': '209sontung-1dcnn-transformer-250cls',
        },
        status=HTTPStatus.OK,
    )
