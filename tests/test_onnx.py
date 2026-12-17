"""Regression checks: the exported model must keep matching PyTorch, accept any
batch size, and the INT8 model must not lose more than 0.5 percentage points.

Run after src/train.py, src/export.py and src/quantize.py:  pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import ONNX_FP32, ONNX_INT8_STATIC, load_model, load_test_set  # noqa: E402

N = 2000


@pytest.fixture(scope="module")
def data():
    x, y = load_test_set()
    return x[:N], y[:N]


@pytest.fixture(scope="module")
def ref(data):
    with torch.no_grad():
        return load_model()(torch.from_numpy(data[0])).numpy()


def run(path, x):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"input": x})[0]


def test_fp32_logits_match_pytorch(data, ref):
    out = run(ONNX_FP32, data[0])
    assert np.abs(out - ref).max() < 1e-4


def test_fp32_predictions_identical(data, ref):
    assert (run(ONNX_FP32, data[0]).argmax(1) == ref.argmax(1)).all()


@pytest.mark.parametrize("batch", [1, 7, 64])
def test_dynamic_batch(data, ref, batch):
    out = run(ONNX_FP32, data[0][:batch])
    assert out.shape == (batch, 10)
    assert np.abs(out - ref[:batch]).max() < 1e-4


def test_int8_accuracy_drop_small(data, ref):
    y = data[1]
    acc_fp32 = (ref.argmax(1) == y).mean()
    acc_int8 = (run(ONNX_INT8_STATIC, data[0]).argmax(1) == y).mean()
    assert acc_fp32 - acc_int8 <= 0.005
