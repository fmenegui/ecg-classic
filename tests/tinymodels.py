"""Tiny deterministic ONNX stand-ins for the hybrid networks (built with onnx.helper, no torch).

They follow the real models' contracts (input "x" (n, 3, h, w) RGB 0..1) so the hybrid code paths
run in CI without the 100 MB trained weights:
- row model: output "logit" (n, 1, h, w) = GAIN * (darkness - 0.5); the darkest pixel of a column
  is the trace, which is what the row decoder looks for.
- page model: output "y" (n, 15, h, w): baseline and lead-change logits and 13 class logits, all
  affine in the darkness (a fixed 1x1 convolution). Not a good page reader; a deterministic one.
- ink model: as the row model (trace-ink logit from darkness).
- restorer: output (n, 3, h, w), a residual 0.05 * (0.5 - x) (a slight contrast reduction).
- start model: input (n, 3, 64, 192), output "dx" (n, 1) = 0.3 px for every crop.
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


def _affine_graph(out_name, scale, bias):
    """y = scale * x + bias, channel-wise identity (the restorer's residual)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, "h", "w"])
    y = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, ["n", 3, "h", "w"])
    inits = [numpy_helper.from_array(np.array([scale], np.float32), "s"),
             numpy_helper.from_array(np.array([bias], np.float32), "b")]
    nodes = [helper.make_node("Mul", ["x", "s"], ["t"]), helper.make_node("Add", ["t", "b"], [out_name])]
    m = helper.make_model(helper.make_graph(nodes, "tiny", [x], [y], inits),
                          opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


def _start_graph(dx):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, 64, 192])
    y = helper.make_tensor_value_info("dx", TensorProto.FLOAT, ["n", 1])
    inits = [numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax"),
             numpy_helper.from_array(np.array([1], np.int64), "ax1"),
             numpy_helper.from_array(np.array([0.0], np.float32), "z"),
             numpy_helper.from_array(np.array([dx], np.float32), "d")]
    nodes = [helper.make_node("ReduceMean", ["x", "ax"], ["m"], keepdims=0),
             helper.make_node("Mul", ["m", "z"], ["m0"]),
             helper.make_node("Add", ["m0", "d"], ["m1"]),
             helper.make_node("Unsqueeze", ["m1", "ax1"], ["dx"])]
    m = helper.make_model(helper.make_graph(nodes, "tiny", [x], [y], inits),
                          opset_imports=[helper.make_opsetid("", 18)])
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
    ink = os.path.join(dirpath, "ink.onnx")
    onnx.save(_darkness_graph("logit", 1, [40.0], [-20.0]), ink)
    restore = os.path.join(dirpath, "restore.onnx")
    onnx.save(_affine_graph("y", -0.05, 0.025), restore)
    start = os.path.join(dirpath, "start.onnx")
    onnx.save(_start_graph(0.3), start)
    grid = os.path.join(dirpath, "grid.onnx")          # 9 phase/confidence maps (gridmodel)
    onnx.save(_darkness_graph("y", 9, [1.0] * 9, [0.0] * 8 + [-4.0]), grid)
    dewarp = os.path.join(dirpath, "dewarp.onnx")      # 2 coordinates + visibility (dewarp)
    onnx.save(_darkness_graph("y", 3, [0.0, 0.0, 0.0], [0.0, 0.0, -8.0]), dewarp)
    return {"row": row, "page": page, "ink": ink, "restore": restore, "start": start, "grid": grid,
            "dewarp": dewarp}
