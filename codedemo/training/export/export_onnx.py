from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from training.common.io_utils import read_json, write_json, write_text
from training.config import TrainingConfig, create_default_config


def _build_notes(onnx_status: dict[str, Any]) -> str:
    lines = [
        "This export always emits a backend-loadable JSON RNN bundle and labels file.",
        "Use HOLISTIC_MODEL_PATH=...recognition_model.json and HOLISTIC_LABELS_PATH=...labels.txt",
    ]
    if onnx_status["available"]:
        lines.append(
            "An ONNX artifact was also emitted. You can point HOLISTIC_MODEL_PATH at recognition_model.onnx."
        )
    else:
        lines.append(
            "ONNX export was skipped because the local `onnx` package is not installed."
        )
    return "\n".join(lines) + "\n"


def _maybe_export_onnx_artifact(
    artifact: dict[str, Any],
    export_dir: Path,
) -> dict[str, Any]:
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        return {
            "available": False,
            "path": None,
            "reason": "onnx package is not installed",
        }

    feature_dimension = int(artifact["feature_dimension"])
    input_frames = int(artifact["input_frames"])
    hidden_size = int(artifact["hidden_size"])
    temporal_summary_mode = str(artifact.get("temporal_summary_mode", "last"))
    class_count = len(artifact["labels"])

    normalization = artifact["normalization"]
    weights = artifact["weights"]

    mean = np.asarray(normalization["mean"], dtype=np.float32).reshape(1, 1, feature_dimension)
    std = np.asarray(normalization["std"], dtype=np.float32).reshape(1, 1, feature_dimension)
    input_weights = np.asarray(weights["input_weights"], dtype=np.float32)
    hidden_weights = np.asarray(weights["hidden_weights"], dtype=np.float32)
    hidden_bias = np.asarray(weights["hidden_bias"], dtype=np.float32)
    output_weights = np.asarray(weights["output_weights"], dtype=np.float32)
    output_bias = np.asarray(weights["output_bias"], dtype=np.float32)

    input_tensor = helper.make_tensor_value_info(
        "features",
        TensorProto.FLOAT,
        [1, input_frames, feature_dimension],
    )
    output_tensor = helper.make_tensor_value_info(
        "logits",
        TensorProto.FLOAT,
        [1, class_count],
    )

    initializers = [
        numpy_helper.from_array(mean, name="mean"),
        numpy_helper.from_array(std, name="std"),
        numpy_helper.from_array(input_weights, name="input_weights"),
        numpy_helper.from_array(hidden_weights, name="hidden_weights"),
        numpy_helper.from_array(hidden_bias.reshape(1, hidden_size), name="hidden_bias"),
        numpy_helper.from_array(output_weights, name="output_weights"),
        numpy_helper.from_array(output_bias.reshape(1, class_count), name="output_bias"),
        numpy_helper.from_array(np.zeros((1, hidden_size), dtype=np.float32), name="hidden_init"),
    ]

    nodes = [
        helper.make_node("Sub", ["features", "mean"], ["normalized_sub"]),
        helper.make_node("Div", ["normalized_sub", "std"], ["normalized"]),
    ]

    hidden_outputs = []
    previous_hidden = "hidden_init"
    for step in range(input_frames):
        gather_index_name = f"step_index_{step}"
        initializers.append(
            numpy_helper.from_array(np.asarray(step, dtype=np.int64), name=gather_index_name)
        )
        step_slice = f"step_slice_{step}"
        step_input = f"step_input_{step}"
        x_proj = f"x_proj_{step}"
        h_proj = f"h_proj_{step}"
        hidden_sum = f"hidden_sum_{step}"
        hidden_out = f"hidden_out_{step}"

        nodes.extend(
            [
                helper.make_node("Gather", ["normalized", gather_index_name], [step_slice], axis=1),
                helper.make_node("Squeeze", [step_slice], [step_input], axes=[1]),
                helper.make_node("MatMul", [step_input, "input_weights"], [x_proj]),
                helper.make_node("MatMul", [previous_hidden, "hidden_weights"], [h_proj]),
                helper.make_node("Add", [x_proj, h_proj], [hidden_sum]),
                helper.make_node("Add", [hidden_sum, "hidden_bias"], [f"{hidden_sum}_biased"]),
                helper.make_node("Tanh", [f"{hidden_sum}_biased"], [hidden_out]),
            ]
        )
        hidden_outputs.append(hidden_out)
        previous_hidden = hidden_out

    if temporal_summary_mode == "last_mean_max":
        nodes.extend(
            [
                helper.make_node("Concat", hidden_outputs, ["hidden_sequence"], axis=0),
                helper.make_node("ReduceMean", ["hidden_sequence"], ["hidden_mean"], axes=[0], keepdims=1),
                helper.make_node("ReduceMax", ["hidden_sequence"], ["hidden_max"], axes=[0], keepdims=1),
                helper.make_node("Concat", [hidden_outputs[-1], "hidden_mean", "hidden_max"], ["summary"], axis=1),
            ]
        )
    elif temporal_summary_mode == "last":
        nodes.append(helper.make_node("Identity", [hidden_outputs[-1]], ["summary"]))
    else:
        raise ValueError(f"Unsupported temporal_summary_mode {temporal_summary_mode!r}.")

    nodes.extend(
        [
            helper.make_node("MatMul", ["summary", "output_weights"], ["logits_matmul"]),
            helper.make_node("Add", ["logits_matmul", "output_bias"], ["logits"]),
        ]
    )

    graph = helper.make_graph(
        nodes,
        "holistic_temporal_rnn_classifier",
        [input_tensor],
        [output_tensor],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 13)],
        producer_name="training.export.export_onnx",
    )
    onnx.checker.check_model(model)

    onnx_path = export_dir / "recognition_model.onnx"
    onnx.save(model, onnx_path)
    return {
        "available": True,
        "path": str(onnx_path),
        "reason": "",
    }


def export_model(config: TrainingConfig | None = None) -> dict[str, str]:
    config = config or create_default_config()
    artifact_path = config.paths.model_output_dir / "model_artifact.json"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Training artifact not found: {artifact_path}")

    artifact = read_json(artifact_path)
    export_dir = config.paths.export_output_dir
    export_dir.mkdir(parents=True, exist_ok=True)

    export_model_path = export_dir / "recognition_model.json"
    labels_path = export_dir / "labels.txt"
    manifest_path = export_dir / "export_manifest.json"
    notes_path = export_dir / "README.txt"

    write_json(export_model_path, artifact)
    write_text(labels_path, "\n".join(artifact["labels"]) + "\n")
    onnx_status = _maybe_export_onnx_artifact(artifact, export_dir)

    artifact_files = {
        "labels": labels_path.name,
        "model_json": export_model_path.name,
    }
    if onnx_status["available"] and onnx_status["path"]:
        artifact_files["model_onnx"] = Path(onnx_status["path"]).name

    write_json(
        manifest_path,
        {
            "artifact_files": artifact_files,
            "backend_mode": "model",
            "backend_runtime": "json-rnn",
            "expected_backend_contract": "[1, frames, feature_dimension] -> logits",
            "model_format": artifact["model_type"],
            "onnx_export": onnx_status,
            "preferred_backend_runtime": "onnx" if onnx_status["available"] else "json-rnn",
            "preprocessing": artifact.get("preprocessing", {}),
            "temporal_summary_mode": artifact.get("temporal_summary_mode", "last"),
        },
    )
    write_text(notes_path, _build_notes(onnx_status))

    result = {
        "labels_path": str(labels_path),
        "manifest_path": str(manifest_path),
        "model_path": str(export_model_path),
        "notes_path": str(notes_path),
    }
    if onnx_status["available"] and onnx_status["path"]:
        result["onnx_model_path"] = str(onnx_status["path"])
    return result


def main() -> int:
    config = create_default_config()
    try:
        paths = export_model(config)
    except FileNotFoundError as error:
        print(error)
        print("Run training/train/train_tsl_classifier.py first.")
        return 1

    print(f"Wrote backend model export: {paths['model_path']}")
    print(f"Wrote labels file: {paths['labels_path']}")
    if "onnx_model_path" in paths:
        print(f"Wrote ONNX model export: {paths['onnx_model_path']}")
    print(f"Wrote export manifest: {paths['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
