"""Export trained BiGRU to ONNX for use with codedemo backend."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "shared"))


class BiGRUClassifier(nn.Module):
    def __init__(self, input_dim=372, hidden_dim=128, num_layers=2,
                 num_classes=4, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        _, h_n = self.gru(x)
        fwd = h_n[-2]
        bwd = h_n[-1]
        h = torch.cat([fwd, bwd], dim=-1)
        h = self.dropout(h)
        return self.classifier(h)


def export():
    weights_path = Path("artifacts/gru_weights.pt")
    onnx_path    = Path("artifacts/gru_model.onnx")

    if not weights_path.exists():
        print(f"ERROR: {weights_path} not found. Run notebook.ipynb first.")
        sys.exit(1)

    model = BiGRUClassifier()
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    # Dummy input: (batch=1, frames=160, features=372)
    dummy = torch.zeros(1, 160, 372)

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
    print(f"Input:  (batch, frames, 372)  — frames is dynamic")
    print(f"Output: (batch, 4)")
    print()
    print("To use with codedemo backend:")
    print(f'  $env:HOLISTIC_RECOGNIZER_MODE = "model"')
    print(f'  $env:HOLISTIC_MODEL_PATH      = "{onnx_path.resolve()}"')
    print(f'  $env:HOLISTIC_LABELS_PATH     = "M:\\ForClaudePipeline\\codedemo\\training\\artifacts\\labels.txt"')
    print(f'  py -3.11 .\\tools\\holistic_demo.py')


if __name__ == "__main__":
    export()
