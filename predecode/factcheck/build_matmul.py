"""Generate two algebraically equivalent 8-bit projection tests.

One uses signed weights centered at 0, the other unsigned weights centered at
128. The float input is chosen to quantize exactly to [0,255] with unit scale.
This optional builder needs onnx 1.20.1. The probe itself uses the two prebuilt
fixtures, numpy, pyarrow, tokenizers and ONNX Runtime. No model is downloaded here.
"""

import base64
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


def make(signed, dynamic):
    z = 0 if signed else 128
    dt = np.int8 if signed else np.uint8
    w = np.tile(np.array([127, -127, 96, -96, 63, -63, 1, -1], dtype=np.int32), (128, 4))
    initial = [
        nh.from_array((w + z).astype(dt), name="B"),
        nh.from_array(np.array(z, dtype=dt), name="b_zero"),
    ]
    if dynamic:
        initial.append(nh.from_array(np.array(1.0, dtype=np.float32), name="b_scale"))
        nodes = [
            h.make_node("DynamicQuantizeLinear", ["X"], ["A", "a_scale", "a_zero"]),
            h.make_node("MatMulInteger", ["A", "B", "a_zero", "b_zero"], ["I"]),
            h.make_node("Cast", ["I"], ["F"], to=T.FLOAT),
            h.make_node("Mul", ["a_scale", "b_scale"], ["scale"]),
            h.make_node("Mul", ["F", "scale"], ["Y"]),
        ]
        inputs = [h.make_tensor_value_info("X", T.FLOAT, [32, 128])]
        outputs = [h.make_tensor_value_info("Y", T.FLOAT, [32, 32])]
    else:
        initial.append(nh.from_array(np.array(0, dtype=np.uint8), name="a_zero"))
        nodes = [h.make_node("MatMulInteger", ["A", "B", "a_zero", "b_zero"], ["Y"])]
        inputs = [h.make_tensor_value_info("A", T.UINT8, [32, 128])]
        outputs = [h.make_tensor_value_info("Y", T.INT32, [32, 32])]
    g = h.make_graph(nodes, "integer_projection", inputs, outputs, initial)
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8, producer_name="factcheck")
    onnx.checker.check_model(model)
    obj = model.SerializeToString()
    return dict(
        sha256=hashlib.sha256(obj).hexdigest(), compressed_b64=base64.b64encode(zlib.compress(obj)).decode()
    )


if __name__ == "__main__":
    d = {
        k + "_" + mode: make(s, dy)
        for k, s in (("s8", True), ("u8", False))
        for mode, dy in (("raw", False), ("dynamic", True))
    }
    Path("projection_fixtures.json").write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    print("Validated four ONNX graphs")
