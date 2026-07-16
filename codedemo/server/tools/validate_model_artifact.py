from __future__ import annotations

import argparse
from pathlib import Path

from server.services.model_inference_service import ModelInferenceService, ModelLoadError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a holistic recognition model artifact and label file."
    )
    parser.add_argument("--model", required=True, help="Path to the ONNX or JSON model file.")
    parser.add_argument("--labels", required=True, help="Path to the labels file.")
    parser.add_argument("--top-k", type=int, default=3, help="Decoder top-k setting.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        service = ModelInferenceService.from_paths(
            model_path=Path(args.model),
            labels_path=Path(args.labels),
            top_k=args.top_k,
        )
    except ModelLoadError as exc:
        print(f"Validation failed: {exc}")
        return 1

    artifact = service.artifact_info
    print("Validation passed.")
    print(f"Model format: {artifact.model_format}")
    print(f"Input name: {artifact.input_name}")
    print(f"Input shape: {artifact.input_shape}")
    print(f"Output name: {artifact.output_name}")
    print(f"Output shape: {artifact.output_shape}")
    print(f"Label count: {artifact.label_count}")
    print(f"Top-k: {artifact.top_k}")
    if artifact.preprocessing:
        print(f"Preprocessing: {artifact.preprocessing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
