"""Latency benchmark: PyTorch eager vs ONNX Runtime at each graph-optimisation
level, plus the INT8 models. Also records what each optimisation level does to
the graph (node count and op types after optimisation).

Method: fixed random input, warm-up runs discarded, every run timed on its own
with perf_counter, three independent trials per configuration. We report the
median of the per-trial medians and the spread across trials, so a noisy trial
is visible instead of hidden in one number.
"""
import json
import platform
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (MODELS, ONNX_FP32, ONNX_INT8_DYNAMIC, ONNX_INT8_STATIC,
                    RESULTS, load_model)

LEVELS = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}
BATCHES = (1, 64)
THREADS = (1, 4)
TRIALS = 3
RUNS = {1: 300, 64: 60}
WARMUP = {1: 50, 64: 10}


def time_runs(fn, batch):
    for _ in range(WARMUP[batch]):
        fn()
    t = []
    for _ in range(RUNS[batch]):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    t.sort()
    return statistics.median(t), t[int(0.9 * len(t))]


def summarise(trials, batch):
    med = [m for m, _ in trials]
    p90 = [p for _, p in trials]
    m = statistics.median(med)
    return {"median_ms": round(m * 1e3, 4),
            "p90_ms": round(statistics.median(p90) * 1e3, 4),
            "trial_medians_ms": [round(v * 1e3, 4) for v in med],
            "images_per_s": round(batch / m, 1)}


def ort_session(path, level, threads, save_to=None):
    so = ort.SessionOptions()
    so.graph_optimization_level = level
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    if save_to is not None:
        so.optimized_model_filepath = str(save_to)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def graph_after_each_level():
    """Save the optimised graph for each level and count what is left."""
    out = {}
    for name, level in LEVELS.items():
        dst = MODELS / f"opt_{name}.onnx"
        ort_session(ONNX_FP32, level, 1, save_to=dst)
        g = onnx.load(str(dst)).graph
        ops = {}
        for n in g.node:
            ops[n.op_type] = ops.get(n.op_type, 0) + 1
        out[name] = {"nodes": len(g.node), "op_types": dict(sorted(ops.items()))}
    return out


def main():
    rng = np.random.default_rng(0)
    model = load_model()
    results = []
    for threads in THREADS:
        torch.set_num_threads(threads)
        for batch in BATCHES:
            x = rng.standard_normal((batch, 1, 28, 28)).astype(np.float32)
            xt = torch.from_numpy(x)
            configs = [("pytorch_eager", None, None)]
            configs += [(f"ort_fp32_{k}", ONNX_FP32, v) for k, v in LEVELS.items()]
            configs += [("ort_int8_static_qdq", ONNX_INT8_STATIC, LEVELS["all"]),
                        ("ort_int8_dynamic", ONNX_INT8_DYNAMIC, LEVELS["all"])]
            for name, path, level in configs:
                if path is None:
                    def fn():
                        with torch.inference_mode():
                            model(xt)
                else:
                    sess = ort_session(path, level, threads)
                    feed = {"input": x}

                    def fn(sess=sess, feed=feed):
                        sess.run(None, feed)
                trials = [time_runs(fn, batch) for _ in range(TRIALS)]
                row = {"config": name, "batch": batch, "threads": threads,
                       **summarise(trials, batch)}
                results.append(row)
                print(row)

    env = {"cpu": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "onnxruntime": ort.__version__,
           "onnx": onnx.__version__, "trials": TRIALS, "runs": RUNS, "warmup": WARMUP}
    out = {"env": env, "graph_after_optimisation": graph_after_each_level(),
           "latency": results}
    (RESULTS / "bench.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
