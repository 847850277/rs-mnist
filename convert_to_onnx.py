#!/usr/bin/env python3
"""
Convert burn model.mpk to ONNX.
Requirements: pip install torch msgpack numpy onnx
Usage: python3 convert_to_onnx.py
"""

from pathlib import Path
import msgpack
import numpy as np
import torch
import torch.nn as nn
import onnx

MODEL_MPK   = Path("artifacts/model.mpk")
OUTPUT_ONNX = Path("artifacts/mnist.onnx")


# ── 1. Parse burn CompactRecorder mpk ─────────────────────────────────────
def decode_tensor(param: dict) -> np.ndarray:
    raw   = bytes(param["bytes"])
    shape = param["shape"]
    dtype = param["dtype"]
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return arr.astype(np.float32).reshape(shape)


def load_model_mpk(path: Path) -> dict:
    with open(path, "rb") as f:
        data = msgpack.unpackb(f.read(), raw=False, strict_map_key=False)

    item = data["item"]
    weights = {}
    for layer_name, layer_data in item.items():
        if not isinstance(layer_data, dict):
            continue
        for param_name in ("weight", "bias"):
            if param_name not in layer_data:
                continue
            entry = layer_data[param_name]
            if not isinstance(entry, dict) or "param" not in entry:
                continue
            key = f"{layer_name}/{param_name}"
            weights[key] = decode_tensor(entry["param"])
            print(f"  {key:40s}  {weights[key].shape}  {entry['param']['dtype']}")
    return weights


# ── 2. PyTorch model (mirrors src/model.rs) ────────────────────────────────
class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1   = nn.Conv2d(1,  8,  3, padding=0)
        self.conv2   = nn.Conv2d(8,  16, 3, padding=0)
        self.pool    = nn.AdaptiveAvgPool2d((8, 8))
        self.dropout = nn.Dropout(p=0.0)   # disabled for inference
        self.fc1     = nn.Linear(16 * 8 * 8, 256)
        self.fc2     = nn.Linear(256, 10)
        self.relu    = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.dropout(self.conv1(x)))
        x = self.relu(self.dropout(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.dropout(self.fc1(x)))
        return self.fc2(x)


WEIGHT_MAP = {
    "conv1/weight":   ("conv1.weight", False),   # Conv: shape matches directly
    "conv1/bias":     ("conv1.bias",   False),
    "conv2/weight":   ("conv2.weight", False),
    "conv2/bias":     ("conv2.bias",   False),
    "linear1/weight": ("fc1.weight",   True),    # Linear: burn=(in,out) → PT=(out,in), needs .T
    "linear1/bias":   ("fc1.bias",     False),
    "linear2/weight": ("fc2.weight",   True),
    "linear2/bias":   ("fc2.bias",     False),
}


def fill_model(model: MnistCNN, weights: dict):
    state = model.state_dict()
    missing = [k for k in WEIGHT_MAP if k not in weights]
    if missing:
        raise RuntimeError(f"Missing weights: {missing}\nActual keys: {sorted(weights)}")
    for burn_key, (pt_key, needs_transpose) in WEIGHT_MAP.items():
        arr = weights[burn_key].copy()
        if needs_transpose:
            arr = arr.T          # (in, out) → (out, in)
        t = torch.from_numpy(arr)
        assert t.shape == state[pt_key].shape, \
            f"{burn_key}: {t.shape} != {state[pt_key].shape}"
        state[pt_key] = t
    model.load_state_dict(state)


# ── 3. Export ONNX ─────────────────────────────────────────────────────────
def export_onnx(model: MnistCNN, output: Path):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, dummy, str(output),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(output)))
    print(f"\nONNX exported: {output}")
    print("Graph check passed.")


if __name__ == "__main__":
    if not MODEL_MPK.exists():
        print(f"model.mpk not found: {MODEL_MPK}")
        raise SystemExit(1)

    print(f"[1] Loading {MODEL_MPK}")
    weights = load_model_mpk(MODEL_MPK)

    print("\n[2] Building PyTorch model")
    model = MnistCNN()
    fill_model(model, weights)
    print("    Weights loaded OK")

    print("\n[3] Exporting ONNX")
    OUTPUT_ONNX.parent.mkdir(exist_ok=True)
    export_onnx(model, OUTPUT_ONNX)
