"""
Export Phase 1 BiGRU (trained on 23,742 clips, 45 classes) to ONNX.

Run this after downloading the .pt file from Google Drive:
    MyDrive/tsl_training/output/bigru_phase1_v2.pt  ->  experiments/bigru/artifacts/bigru_phase1_v2.pt
    MyDrive/tsl_training/output/labels.json         ->  experiments/bigru/artifacts/labels_phase1.json

Usage:
    py -3.11 experiments/bigru/export_phase1_onnx.py                         # default: bigru_phase1.pt
    py -3.11 experiments/bigru/export_phase1_onnx.py --weights bigru_phase1_v2.pt  # v2 proper split
Output:
    experiments/bigru/artifacts/<stem>.onnx
"""

import argparse
import sys
from pathlib import Path
import json
import torch
import torch.nn as nn

ARTIFACTS = Path(__file__).parent / "artifacts"


class BiGRUClassifier(nn.Module):
    """Matches Cell 4 architecture from train_bigru_fullset_23k.ipynb."""

    def __init__(self, input_dim=180, hidden=256, layers=2, num_classes=45, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        _, h = self.gru(x)
        h = torch.cat([h[-2], h[-1]], dim=-1)
        return self.classifier(h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", default="bigru_phase1.pt",
        help="Filename inside artifacts/ (e.g. bigru_phase1_v2.pt). Default: bigru_phase1.pt"
    )
    args = parser.parse_args()

    weights_path = ARTIFACTS / args.weights
    onnx_path = ARTIFACTS / (Path(args.weights).stem + ".onnx")
    labels_path = ARTIFACTS / "labels_phase1.json"

    if not weights_path.exists():
        print(f"ERROR: {weights_path} not found.")
        print("Download from Google Drive: MyDrive/tsl_training/output/bigru_phase1_v2.pt")
        sys.exit(1)

    if not labels_path.exists():
        print(f"WARNING: {labels_path} not found.")
        print("Download from Google Drive: MyDrive/tsl_training/output/labels.json -> artifacts/labels_phase1.json")

    labels = []
    if labels_path.exists():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        num_classes = len(labels)
        print(f"Labels: {num_classes} classes")
    else:
        num_classes = 45
        print(f"Labels file not found; assuming {num_classes} classes")

    model = BiGRUClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(str(weights_path), map_location="cpu"))
    model.eval()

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

    print(f"Exported: {onnx_path}")
    print(f"Input :  (batch, 120, 180)")
    print(f"Output:  (batch, {num_classes})")
    print()
    print("To run the demo:")
    print(f"  $env:HOLISTIC_MODEL_PATH  = '{onnx_path.resolve()}'")
    print(f"  $env:HOLISTIC_LABELS_PATH = '{labels_path.resolve()}'")
    print(f"  $env:HOLISTIC_RECOGNIZER_MODE = 'model'")
    print(f"  py -3.11 experiments/demo_server.py")
    print(f"  Open: http://127.0.0.1:8020/web/demo-tsl/")


if __name__ == "__main__":
    main()
