"""Tiny deterministic ONNX stand-ins for the hybrid networks (built with onnx.helper, no torch).

They follow the real models' contracts (input "x" (n, 3, h, w) RGB 0..1) so the hybrid code paths
run in CI without the 100 MB trained weights:
- row model: output "logit" (n, 1, h, w) = GAIN * (darkness - 0.5); the darkest pixel of a column
  is the trace, which is what the row decoder looks for.
- page model: output "y" (n, 15, h, w): baseline and lead-change logits and 13 class logits, all
  affine in the darkness (a fixed 1x1 convolution). Not a good page reader; a deterministic one.
"""
from __future__ import annotations

import json
import os

import numpy as np


def _darkness_graph(out_name, n_out, w, b):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, "h", "w"])
    y = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, ["n", n_out, "h", "w"])
    inits = [numpy_helper.from_array(np.array([1.0], np.float32), "one"),
             numpy_helper.from_array(np.asarray(w, np.float32).reshape(n_out, 1, 1, 1), "W"),
             numpy_helper.from_array(np.asarray(b, np.float32).reshape(n_out), "B"),
             numpy_helper.from_array(np.array([1], np.int64), "ax")]
    nodes = [helper.make_node("ReduceMean", ["x", "ax"], ["g"], keepdims=1),
             helper.make_node("Sub", ["one", "g"], ["d"]),
             helper.make_node("Conv", ["d", "W", "B"], [out_name])]
    g = helper.make_graph(nodes, "tiny", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


def build(dirpath: str, xup: int = 2) -> dict:
    """Write row.onnx (+ row.json with xup) and page.onnx into dirpath; returns their paths."""
    import onnx
    os.makedirs(dirpath, exist_ok=True)
    row = os.path.join(dirpath, "row.onnx")
    page = os.path.join(dirpath, "page.onnx")
    onnx.save(_darkness_graph("logit", 1, [40.0], [-20.0]), row)
    with open(os.path.join(dirpath, "row.json"), "w") as f:
        json.dump({"xup": xup, "gen": "tiny"}, f)
    w = [30.0, 0.0] + [0.0] * 13
    b = [-16.0, -10.0, 2.0] + [0.1 * k for k in range(12)]
    onnx.save(_darkness_graph("y", 15, w, b), page)
    return {"row": row, "page": page}
