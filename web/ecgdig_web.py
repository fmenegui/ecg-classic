"""The Python side of the web digitizer, run by Pyodide inside the browser's worker (web/worker.js).

`install_onnxruntime_shim()` puts a small `onnxruntime` module in `sys.modules` whose
`InferenceSession` runs the networks with onnxruntime-web (JavaScript) and waits for each result
with JSPI (`pyodide.ffi.run_sync`), so `ecgdig` uses its ONNX networks unchanged.
`process(path, networks)` reads one image and returns everything the page shows and offers for
download. Nothing leaves the browser.
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np

ROW_MODEL = "/models/row.onnx"  # with /models/row.json beside it (the row network's scale)
PAGE_MODEL = "/models/page.onnx"


def install_onnxruntime_shim():
    import js  # the worker's global scope
    from pyodide.ffi import run_sync, to_js

    class SessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1
            self.graph_optimization_level = None
            self.log_severity_level = 3

    class _Arg:
        def __init__(self, name):
            self.name = name
            self.shape = None
            self.type = "tensor(float)"

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None, **_):
            self._key = str(path)
            with open(path, "rb") as f:
                data = f.read()
            names = run_sync(js.ecgdigOrt.load(self._key, to_js(data)))
            self._inputs, self._outputs = (str(names[0]).split(","), str(names[1]).split(","))

        def get_inputs(self):
            return [_Arg(n) for n in self._inputs]

        def get_outputs(self):
            return [_Arg(n) for n in self._outputs]

        def run(self, output_names, feeds, run_options=None):
            (name, arr), *rest = feeds.items()
            if rest:
                raise NotImplementedError("one input per network")
            a = np.ascontiguousarray(arr, dtype=np.float32)
            out = run_sync(js.ecgdigOrt.run(self._key, name, to_js(memoryview(a.reshape(-1))), to_js(list(a.shape))))
            dims = [int(d) for d in out.dims.to_py()]
            res = np.frombuffer(out.data.to_py(), np.float32).reshape(dims).copy()
            return [res]

    mod = types.ModuleType("onnxruntime")
    mod.SessionOptions = SessionOptions
    mod.InferenceSession = InferenceSession
    mod.get_available_providers = lambda: ["CPUExecutionProvider"]
    mod.__version__ = "web"
    sys.modules["onnxruntime"] = mod


def rotation_degrees(rot) -> int | None:
    """digitize()'s rotation (str of the cv2.rotate code it applied, or "None") as clockwise degrees."""
    import cv2

    codes = {
        "None": 0,
        str(cv2.ROTATE_90_CLOCKWISE): 90,
        str(cv2.ROTATE_180): 180,
        str(cv2.ROTATE_90_COUNTERCLOCKWISE): -90,
    }
    return codes.get(str(rot))


def summary(res: dict) -> dict:
    """What the page shows next to the pictures."""
    q = res.get("quality") or {}
    leads = []
    for name in res["leads"]:
        lq = (q.get("leads") or {}).get(name) or {}
        sig = np.asarray(res["signals"], float)[list(res["leads"]).index(name)]
        fin = np.isfinite(sig)
        leads.append(
            dict(
                name=name,
                seconds=round(float(fin.sum()) / float(res["fs"]), 2),
                score=None if lq.get("score") is None else round(float(lq["score"]), 3),
                flags=list(lq.get("flags") or []),
            )
        )
    return dict(
        layout=str(res.get("layout")),
        speed=res.get("speed_mm_per_s"),
        speed_source=str(res.get("speed_source")),
        gain=res.get("gain_mm_per_mv"),
        duration=res.get("duration_s"),
        rotation=rotation_degrees(res.get("rotation")),
        page_score=None if q.get("score") is None else round(float(q["score"]), 3),
        layout_confidence=((q.get("page") or {}).get("layout_confidence")),
        leads=leads,
    )


def process(path: str, networks: bool = True) -> dict:
    """Read the ECG image at `path`; return the files and the summary (bytes as Python bytes)."""
    from ecgdig import Config, digitize, export

    cfg = Config(row_model=ROW_MODEL, page_model=PAGE_MODEL) if networks else Config()
    t0 = time.time()
    res = digitize(path, cfg, return_debug=True)
    seconds = time.time() - t0
    hea, dat = export.to_wfdb(res, "ecg")
    out = dict(
        summary=summary(res) | dict(seconds=round(seconds, 1), model="hybrid" if networks else "classical"),
        csv=export.to_csv(res),
        json=export.to_json(res),
        wfdb_hea=hea,
        wfdb_dat=dat,
        printout_png=export.png(export.render_printout(res["signals"], res["leads"], res["fs"])),
        overlay_jpg=export.jpg(res["debug_image"]),
    )
    return out
