"""Post-training INT8 quantisation with ONNX Runtime, then accuracy on the
full MNIST test set for every variant.

Variants
  static QDQ, per-channel weights   (calibrated on 1000 training images)
  static QDQ, per-tensor weights    (same calibration)
  dynamic                           (weights only, activations quantised at run time)
"""
import json

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import (MODELS, ONNX_FP32, ONNX_INT8_DYNAMIC, ONNX_INT8_STATIC,
                    ONNX_PREP, RESULTS, calib_arrays, load_test_set)

ONNX_INT8_STATIC_PT = MODELS / "cnn_int8_qdq_per_tensor.onnx"


class Reader(CalibrationDataReader):
    def __init__(self, x, batch=50):
        self._it = iter([{"input": x[i:i + batch]} for i in range(0, len(x), batch)])

    def get_next(self):
        return next(self._it, None)


def accuracy(path, x, y, ref_pred=None):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    pred = np.concatenate([sess.run(None, {"input": x[i:i + 1000]})[0].argmax(1)
                           for i in range(0, len(x), 1000)])
    out = {"accuracy": float((pred == y).mean()),
           "file_kb": round(path.stat().st_size / 1024, 1)}
    if ref_pred is not None:
        out["agrees_with_fp32"] = float((pred == ref_pred).mean())
    return out, pred


def main():
    quant_pre_process(str(ONNX_FP32), str(ONNX_PREP))
    calib = calib_arrays(1000)

    for per_channel, path in ((True, ONNX_INT8_STATIC), (False, ONNX_INT8_STATIC_PT)):
        quantize_static(str(ONNX_PREP), str(path), Reader(calib),
                        quant_format=QuantFormat.QDQ, per_channel=per_channel,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)

    # ConvInteger on the ORT CPU provider needs uint8 weights.
    quantize_dynamic(str(ONNX_PREP), str(ONNX_INT8_DYNAMIC), weight_type=QuantType.QUInt8)

    x, y = load_test_set()
    res = {}
    res["fp32"], ref = accuracy(ONNX_FP32, x, y)
    for name, path in (("int8_static_per_channel", ONNX_INT8_STATIC),
                       ("int8_static_per_tensor", ONNX_INT8_STATIC_PT),
                       ("int8_dynamic", ONNX_INT8_DYNAMIC)):
        res[name], _ = accuracy(path, x, y, ref)
    (RESULTS / "quantize.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
