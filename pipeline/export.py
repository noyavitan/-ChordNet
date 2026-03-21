"""Export trained model to ONNX with companion metadata JSON."""
import json
import torch
import numpy as np
from config import (
    SAMPLE_RATE, WINDOW_SIZE, GATE_THRESHOLD_DB, MODELS_DIR,
    N_CHROMA, CHROMA_STACK_FRAMES, EMA_SMOOTHING, HOP_SIZE
)


def export_onnx(model, class_names, label_to_idx, feat_dim):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy_input = torch.randn(1, feat_dim)
    onnx_path = MODELS_DIR / "chord_classifier.onnx"

    torch.onnx.export(
        model, dummy_input, str(onnx_path),
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    metadata = {
        "sample_rate": SAMPLE_RATE,
        "window_size": WINDOW_SIZE,
        "hop_size": HOP_SIZE,
        "n_chroma": N_CHROMA,
        "chroma_stack_frames": CHROMA_STACK_FRAMES,
        "feature_dim": feat_dim,
        "normalization": "peak",
        "gate_threshold_db": GATE_THRESHOLD_DB,
        "ema_smoothing": EMA_SMOOTHING,
        "n_classes": len(class_names),
        "labels": class_names,
        "label_to_index": label_to_idx,
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nONNX model saved to: {onnx_path}")
    print(f"Metadata saved to:   {meta_path}")
    print(f"Model size: {onnx_path.stat().st_size / 1024:.1f} KB")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path))
    test_input = np.random.randn(1, feat_dim).astype(np.float32)
    result = sess.run(None, {"input": test_input})
    print(f"ONNX validation: output shape {result[0].shape}")
    print(f"Export successful!\n")

    return onnx_path, meta_path
