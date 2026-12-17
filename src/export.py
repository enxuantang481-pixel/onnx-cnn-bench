"""Export the trained model to ONNX, check it, and compare ORT against PyTorch."""
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import ONNX_FP32, RESULTS, load_model, load_test_set

OPSET = 18


def export():
    model = load_model()
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, dummy, str(ONNX_FP32),
        input_names=["input"], output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=4096)}},
        opset_version=OPSET, dynamo=True, external_data=False,
    )
    m = onnx.load(str(ONNX_FP32))
    onnx.checker.check_model(m, full_check=True)
    return m


def parity(n=10000):
    """Run the whole test set through PyTorch and ONNX Runtime (all graph
    optimisations on) and report how far apart the logits are."""
    model = load_model()
    x, y = load_test_set()
    x, y = x[:n], y[:n]
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(ONNX_FP32), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": x})[0]
    diff = np.abs(out - ref)
    return {
        "images": int(n),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "argmax_agreement": float((out.argmax(1) == ref.argmax(1)).mean()),
        "acc_pytorch": float((ref.argmax(1) == y).mean()),
        "acc_ort": float((out.argmax(1) == y).mean()),
    }


def main():
    m = export()
    ops = sorted({n.op_type for n in m.graph.node})
    res = {"opset": OPSET, "nodes": len(m.graph.node), "op_types": ops,
           "file_kb": round(ONNX_FP32.stat().st_size / 1024, 1), **parity()}
    (RESULTS / "export_parity.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
