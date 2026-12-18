# onnx-cnn-bench

[![CI](https://github.com/enxuantang481-pixel/onnx-cnn-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/enxuantang481-pixel/onnx-cnn-bench/actions/workflows/ci.yml)

A small, reproducible study of what happens to a CNN between PyTorch and ONNX Runtime on a CPU:
export and numerical parity, what each graph-optimisation level changes, INT8 post-training
quantisation, and where the time goes according to the profiler trace.

The model is deliberately small (a two-conv-layer MNIST classifier, 0.42 M parameters, 98.93 %
test accuracy). The point is the method, not the model.

## Results at a glance

| Question | Answer (numbers below) |
|---|---|
| Does the ONNX model compute the same thing? | Yes. Over all 10 000 test images the largest logit difference is 7.6e-6 and every prediction is identical. |
| What do the optimisation levels buy? | At batch 64, 1 thread: 16.2 ms with no optimisation, 14.9 ms with op fusion (`extended`), 9.7 ms with `all`, which switches the convolutions to the blocked NCHWc layout. |
| Is INT8 worth it? | Static INT8 keeps accuracy (98.90 % vs 98.93 %), makes the file 3.9x smaller and is 1.3x faster on 1 thread. On 4 threads it is slower than FP32. |
| Why is INT8 slower on 4 threads? | The profiler trace shows one layout `Transpose` (NHWC to NCHW before the classifier) taking about 53 us on 1 thread but about 950 us on 4 threads, 22–23 % of the run. Reproduced in three separate runs. |
| Dynamic INT8? | Slower than FP32 everywhere. Quantising activations at run time does not pay off for a conv-dominated model. |

## Setup

- Intel Core Ultra 9 185H (hybrid P/E cores), 16 GB, Windows 11, on mains power, no core pinning.
- Python 3.13, PyTorch 2.10 (CPU), ONNX 1.23.2, ONNX Runtime 1.32.0 (CPU execution provider).
- Export with the `torch.export`-based exporter (`dynamo=True`), opset 18, dynamic batch dimension.

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\train.py        # 3 epochs on CPU, ~2.5 min, saves models/cnn_fp32.pt
.venv\Scripts\python src\export.py       # ONNX export, checker, parity on the full test set
.venv\Scripts\python src\quantize.py     # INT8 variants + accuracy on the full test set
.venv\Scripts\python src\bench.py        # latency table + graph after each optimisation level
.venv\Scripts\python src\profile_ops.py  # per-operator time from the ORT profiler
.venv\Scripts\python -m pytest -q        # regression checks
```

Every script writes its numbers to `results/*.json`; the tables below are copied from there.

GitHub Actions reruns the chain on every push (`.github/workflows/ci.yml`): train for one epoch, export, quantise, then the pytest regression checks on Ubuntu. It does not run the latency benchmark, because a shared runner gives no stable timing.

## 1. Export and parity

`src/export.py`, `results/export_parity.json`

| | |
|---|---|
| ONNX graph | 10 nodes: Conv, Relu, MaxPool, Reshape, Gemm. The exporter already folds each BatchNorm into its Conv. |
| Max / mean abs logit difference vs PyTorch (10 000 images) | 7.6e-6 / 7.1e-7 |
| Prediction agreement | 100 % |
| Accuracy, PyTorch / ORT | 98.93 % / 98.93 % |

`tests/test_onnx.py` turns this into regression checks: logits within 1e-4 of PyTorch, identical
predictions, batch sizes 1, 7 and 64 all accepted, and INT8 accuracy no more than 0.5 percentage
points below FP32.

## 2. Graph-optimisation levels

`src/bench.py`, `results/bench.json`. ORT can save the graph after optimisation; this is what is left
at each level:

| Level | Nodes | What changed |
|---|---|---|
| disabled | 10 | as exported |
| basic | 10 | nothing to do: constant folding and BN folding already happened at export |
| extended | 7 | Conv+Relu fused into `FusedConv` (x2), Gemm+Relu into `FusedGemm` |
| all | 8 | convolutions and pooling moved to the blocked NCHWc layout (`com.microsoft.nchwc`), one `ReorderOutput` added at the end |

## 3. Latency

Median over three independent trials (300 timed runs each at batch 1, 60 at batch 64, after warm-up);
the per-trial medians are in `results/bench.json`. Times in ms, lower is better.

| Configuration | b=1, 1 thread | b=1, 4 threads | b=64, 1 thread | b=64, 4 threads |
|---|---|---|---|---|
| PyTorch eager | 1.163 | 0.603 | 53.75 | 13.13 |
| ORT FP32, disabled | 0.313 | 0.162 | 16.22 | 4.16 |
| ORT FP32, basic | 0.334 | 0.167 | 16.29 | 4.13 |
| ORT FP32, extended | 0.324 | 0.138 | 14.87 | 3.79 |
| ORT FP32, all | 0.201 | **0.101** | 9.65 | **2.50** |
| ORT INT8 static (QDQ) | **0.152** | 0.106 | **7.32** | 3.33 |
| ORT INT8 dynamic | 0.314 | 0.284 | 19.18 | 10.49 |

Reading the table:

- `basic` is the same as `disabled` within noise, which matches the unchanged graph above.
- Fusion (`extended`) gives about 8 % at batch 64. The layout change in `all` gives another 1.5x.
- The PyTorch number is plain eager mode with default settings (no `torch.compile`, no channels-last).
  It is a reference point, not a tuned baseline, so the ORT-vs-PyTorch ratio should not be quoted as
  a general result.

## 4. INT8 quantisation

`src/quantize.py`, `results/quantize.json`. Static quantisation is calibrated with MinMax on 1 000
training images (never on the test set); weights INT8, activations UINT8.

| Model | Test accuracy | Same prediction as FP32 | File size |
|---|---|---|---|
| FP32 | 98.93 % | — | 1662 KB |
| INT8 static, per-channel weights | 98.90 % | 99.94 % | 431 KB |
| INT8 static, per-tensor weights | 98.91 % | 99.91 % | 428 KB |
| INT8 dynamic | 98.91 % | 99.92 % | 425 KB |

Per-channel and per-tensor make no measurable difference on a model this small.

## 5. Where the time goes (profiler trace)

`src/profile_ops.py`, `results/profile.json`. Batch 64, all optimisations, kernel time summed by
op type from the ORT Chrome trace. The script also writes the raw traces (`results/trace_*.json`,
not committed because of their size); they open in Perfetto or `chrome://tracing`.

| | FP32, 1 thread | FP32, 4 threads | INT8, 1 thread | INT8, 4 threads |
|---|---|---|---|---|
| Kernel time per run | 9.9 ms | 2.9 ms | 7.7 ms | 4.2 ms |
| Convolutions | 82.8 % | 76.5 % | 89.8 % | 61.8 % |
| Fully connected | 10.0 % | 13.1 % | 4.3 % | 4.7 % |
| MaxPool | 6.1 % | 7.3 % | 4.3 % | 8.7 % |
| Layout `Transpose` | — | — | 0.7 % | **22.5 %** |

The INT8 graph runs its convolutions in NHWC and transposes the 64x7x7x64 uint8 activation back to
NCHW before the classifier. That one transpose takes about 53 us on one thread and about 950 us on
four (912–969 us across three runs; the table is the last run), while every other kernel gets faster with more threads. It
accounts for most of the gap between INT8 and FP32 at 4 threads. I have not traced the cause inside
ONNX Runtime; a possible fix to test next is to permute the first classifier weights to NHWC order so
the transpose is not needed.

## Limits

- One laptop CPU with hybrid cores and no core pinning. The per-trial medians are in
  `results/bench.json`: batch-64 rows stay within 13 % across trials, but at batch 1 one trial
  can be off by up to 40 % (ORT `extended`, 1 thread), so small batch-1 differences such as
  `disabled` vs `extended` are within noise.
- Times include the Python call into `InferenceSession.run`, which matters at batch 1.
- MNIST is a toy workload. The findings about fusion, layout and the INT8 transpose are about this
  graph on this CPU, not general claims about ONNX Runtime.
