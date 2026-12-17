"""Shared pieces: the model, the data loaders and a few paths."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
for d in (DATA, MODELS, RESULTS):
    d.mkdir(exist_ok=True)

WEIGHTS = MODELS / "cnn_fp32.pt"
ONNX_FP32 = MODELS / "cnn_fp32.onnx"
ONNX_PREP = MODELS / "cnn_fp32_prep.onnx"      # after ORT quantization pre-processing
ONNX_INT8_STATIC = MODELS / "cnn_int8_qdq.onnx"
ONNX_INT8_DYNAMIC = MODELS / "cnn_int8_dynamic.onnx"

MEAN, STD = 0.1307, 0.3081   # standard MNIST normalisation


class SmallCNN(nn.Module):
    """Two conv blocks with BatchNorm, then two fully connected layers, about
    0.42 M parameters. The exporter already folds each BatchNorm into its Conv,
    so the ONNX graph has no BatchNormalization node."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 28 -> 14
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _tf():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


def mnist(train: bool):
    return datasets.MNIST(DATA, train=train, download=True, transform=_tf())


def load_test_set():
    """Whole MNIST test set as float32 NCHW numpy plus labels."""
    ds = mnist(train=False)
    x = ((ds.data.numpy().astype(np.float32) / 255.0) - MEAN) / STD
    return x[:, None, :, :], ds.targets.numpy()


def calib_arrays(n=1000, seed=0):
    """n training images for INT8 calibration (never the test set)."""
    ds = mnist(train=True)
    idx = np.random.default_rng(seed).choice(len(ds), size=n, replace=False)
    x = ((ds.data.numpy()[idx].astype(np.float32) / 255.0) - MEAN) / STD
    return x[:, None, :, :]


def load_model():
    m = SmallCNN()
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return m.eval()
