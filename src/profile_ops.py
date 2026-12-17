"""Per-operator time from the ONNX Runtime profiler trace.

Runs the FP32 (all optimisations) and the static INT8 model with profiling on,
batch 64, with 1 and with 4 intra-op threads, and adds up the time of every
kernel by op type.
The raw Chrome-trace JSON files are kept in results/ so they can be opened in
chrome://tracing or Perfetto.
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

from common import ONNX_FP32, ONNX_INT8_STATIC, RESULTS

BATCH, RUNS, WARMUP = 64, 100, 10


def profile(path, tag, threads):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    so.enable_profiling = True
    so.profile_file_prefix = str(RESULTS / f"trace_{tag}")
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((BATCH, 1, 28, 28)).astype(np.float32)
    for _ in range(WARMUP + RUNS):
        sess.run(None, {"input": x})
    trace = Path(sess.end_profiling())
    final = RESULTS / f"trace_{tag}.json"
    shutil.move(trace, final)

    per_op = defaultdict(float)
    per_node = defaultdict(float)
    for ev in json.loads(final.read_text()):
        if ev.get("cat") != "Node" or not ev["name"].endswith("_kernel_time"):
            continue
        per_op[ev["args"]["op_name"]] += ev["dur"]
        per_node[ev["name"].removesuffix("_kernel_time")] += ev["dur"]
    total = sum(per_op.values())
    # the trace also covers the warm-up runs; shares are unaffected
    ops = sorted(per_op.items(), key=lambda kv: -kv[1])
    top_nodes = sorted(per_node.items(), key=lambda kv: -kv[1])[:6]
    return {
        "kernel_time_per_run_us": round(total / (WARMUP + RUNS), 1),
        "share_by_op_type": {k: round(100 * v / total, 1) for k, v in ops},
        "top_nodes_share": {k: round(100 * v / total, 1) for k, v in top_nodes},
    }


def main():
    res = {"batch": BATCH}
    for threads in (1, 4):
        res[f"fp32_all_t{threads}"] = profile(ONNX_FP32, f"fp32_t{threads}", threads)
        res[f"int8_static_qdq_t{threads}"] = profile(ONNX_INT8_STATIC, f"int8_t{threads}", threads)
    (RESULTS / "profile.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
