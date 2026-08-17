"""
Export Phase 1 BiGRU to ONNX for use with the demo backend.

Default target: bigru_phase1_v4b.pt  (best model, 66.4% within-signer)
Architecture:   BiGRUAttentionClassifier  (GRU + temporal attention + classifier head)

Usage (run from repo root):
    py -3.11 experiments/bigru/export_phase1_onnx.py
    py -3.11 experiments/bigru/export_phase1_onnx.py --weights bigru_phase1_v4b.pt

Output:
    experiments/bigru/artifacts/<stem>.onnx
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ARTIFACTS = Path(__file__).parent / "artifacts"


class BiGRUAttentionClassifier(nn.Module):
    """Matches architecture in train_bigru_v4b_local.ipynb (cell 3).

    Used by: bigru_phase1_v4b.pt, bigru_crosssigner_C15.pt
    """

    def __init__(self, input_dim=180, hidden=256, layers=2, num_classes=45, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.attn = nn.Linear(hidden * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        weights = torch.softmax(self.attn(out).squeeze(-1), dim=1).unsqueeze(-1)
        return self.classifier((weights * out).sum(dim=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", default="bigru_phase1_v4b.pt",
        help="Filename inside artifacts/. Default: bigru_phase1_v4b.pt",
    )
    args = parser.parse_args()

    weights_path = ARTIFACTS / args.weights
    onnx_path    = ARTIFACTS / (Path(args.weights).stem + ".onnx")
    labels_path  = ARTIFACTS / "labels_phase1.json"

    if not weights_path.exists():
        print(f"ERROR: {weights_path} not found.")
        sys.exit(1)

    if not labels_path.exists():
        print(f"ERROR: {labels_path} not found.")
        sys.exit(1)

    labels      = json.loads(labels_path.read_text(encoding="utf-8"))
    num_classes = len(labels)
    print(f"Labels   : {num_classes} classes")

    model = BiGRUAttentionClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(str(weights_path), map_location="cpu"))
    model.eval()

    # ONNX export uses a fixed sequence length; the backend pads/trims to MAX_LEN=120
    dummy = torch.zeros(1, 120, 180)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    print(f"Exported : {onnx_path}")
    print(f"Input    : (batch=1, frames=120, features=180)  float32")
    print(f"Output   : (batch=1, classes={num_classes})  logits (not softmaxed)")
    print()
    print("To run the demo with this model:")
    print(f'  $env:HOLISTIC_RECOGNIZER_MODE = "model"')
    print(f'  $env:HOLISTIC_MODEL_PATH      = "{onnx_path.resolve()}"')
    print(f'  $env:HOLISTIC_LABELS_PATH     = "{labels_path.resolve()}"')
    print(f'  py -3.11 tools\\holistic_live_dev_server.py')
    print(f'  # Open: http://localhost:8000/web/holistic-live/')


if __name__ == "__main__":
    main()
