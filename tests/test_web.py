"""The in-browser digitizer (web/): the build, the onnxruntime shim, and the numbers duplicated in
JavaScript. The browser itself is tested by hand and in docs/experiments-log.md §15 (headless Chrome)."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
import build  # noqa: E402  (web/build.py)


def _load_web():
    spec = importlib.util.spec_from_file_location("ecgdig_web", ROOT / "web" / "ecgdig_web.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _tiny(path: Path, cout: int):
    """A 3 -> cout 3x3 convolution with input x and output y, like the real networks' signature."""
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.random.default_rng(cout).normal(0, 0.3, (cout, 3, 3, 3)).astype(np.float32), "w")
    node = helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])
    g = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, "h", "w"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", cout, "h", "w"])],
        [w],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return path


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    d = tmp_path_factory.mktemp("web")
    row, page = _tiny(d / "row.onnx", 1), _tiny(d / "page.onnx", 15)
    (d / "row.json").write_text(json.dumps({"xup": 2}))
    out = d / "site"
    build.main(
        [
            "--out",
            str(out),
            "--row-model",
            str(row),
            "--row-meta",
            str(d / "row.json"),
            "--page-model",
            str(page),
            "--no-fp16",
            "--version",
            "test",
        ]
    )
    return out


def test_site_files(site):
    for f in [
        "index.html",
        "app.js",
        "style.css",
        "worker.js",
        "config.json",
        "ecgdig.zip",
        "sample.jpg",
        "models/row.onnx",
        "models/page.onnx",
        ".nojekyll",
    ]:
        assert (site / f).is_file(), f
    cfg = json.loads((site / "config.json").read_text())
    assert cfg["pyodideUrl"] == build.PYODIDE_CDN and cfg["ortUrl"] == build.ORT_CDN
    assert cfg["rowMeta"] == {"xup": 2} and cfg["version"] == "test"
    assert cfg["packages"] == build.PACKAGES
    # the cache key changes with the networks
    assert re.fullmatch(r"models/row\.onnx\?v=[0-9a-f]{16}", cfg["rowModelUrl"])
    assert cfg["rowModelUrl"].split("=")[1] == cfg["pageModelUrl"].split("=")[1]


def test_zip_has_every_module(site):
    names = set(zipfile.ZipFile(site / "ecgdig.zip").namelist())
    want = {f"ecgdig/{p.name}" for p in (ROOT / "ecgdig").glob("*.py")} | {"ecgdig_web.py"}
    assert names == want


def test_fonts_land_where_ocr_looks(site):
    from ecgdig import ocr

    cfg = json.loads((site / "config.json").read_text())
    assert [p for _, p in cfg["fonts"]] == ocr._font_paths()
    for url, p in cfg["fonts"]:
        assert (site / url).read_bytes() == Path(p).read_bytes()
        assert any(p.startswith(d + "/") for d in ocr._FONT_DIRS)


def test_packages_cover_the_dependencies():
    """Every runtime dependency in pyproject.toml is loaded in the browser (by its Pyodide name)."""
    text = (ROOT / "pyproject.toml").read_text()
    deps = re.search(r"^dependencies\s*=\s*\[(.*?)\]", text, re.S | re.M).group(1)
    names = {re.split(r"[<>=!~;\[ ]", d.strip().strip('"'))[0].lower() for d in deps.split(",") if d.strip()}
    pyodide = {"opencv-python-headless": "opencv-python", "opencv-python": "opencv-python"}
    assert {pyodide.get(n, n) for n in names} <= set(build.PACKAGES)


def test_lock_closure():
    lock = {
        "packages": {
            "scikit-image": {"depends": ["numpy", "lazy_loader"]},
            "lazy-loader": {"depends": []},
            "numpy": {"depends": []},
            "pillow": {"depends": []},
        }
    }
    assert build.lock_closure(lock, ["scikit_image"]) == ["lazy-loader", "numpy", "scikit-image"]


def test_selftest_reference(site):
    cfg = json.loads((site / "config.json").read_text())
    for key, cout in [("row", 1), ("page", 15)]:
        ref = cfg["selftest"][key]
        assert ref["shape"] == list(build.SELFTEST_SHAPE)
        assert len(ref["index"]) == len(ref["values"]) == build.SELFTEST_POINTS
        s = ort.InferenceSession(str(site / "models" / f"{key}.onnx"))
        y = s.run(None, {"x": build.selftest_input()})[0].ravel()
        assert y.size == cout * 128 * 256
        np.testing.assert_allclose(y[ref["index"]], ref["values"], atol=1e-4)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_selftest_input_matches_javascript():
    """worker.js selfTestInput() builds the same numbers as build.selftest_input()."""
    src = (ROOT / "web" / "worker.js").read_text()
    fn = re.search(r"function selfTestInput\(.*?\n}\n", src, re.S).group(0)
    js = fn + "const x = selfTestInput([1, 3, 128, 256]); process.stdout.write(JSON.stringify(Array.from(x)));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    np.testing.assert_allclose(np.array(json.loads(out), np.float32), build.selftest_input().ravel(), atol=1e-6)


def test_fp16_keeps_float32_io(tmp_path):
    pytest.importorskip("onnxconverter_common")
    src = _tiny(tmp_path / "a.onnx", 4)
    build.half(src, tmp_path / "b.onnx", True)
    m = onnx.load(str(tmp_path / "b.onnx"))
    assert any(t.data_type == onnx.TensorProto.FLOAT16 for t in m.graph.initializer)
    x = build.selftest_input()
    a = ort.InferenceSession(str(src)).run(None, {"x": x})[0]
    b = ort.InferenceSession(str(tmp_path / "b.onnx")).run(None, {"x": x})[0]
    assert b.dtype == np.float32
    np.testing.assert_allclose(a, b, atol=0.02)
    build.half(tmp_path / "b.onnx", tmp_path / "c.onnx", True)  # already float16: copied
    assert (tmp_path / "c.onnx").read_bytes() == (tmp_path / "b.onnx").read_bytes()


def test_shim_matches_onnxruntime(tmp_path, monkeypatch):
    """The onnxruntime stand-in (JS calls faked with onnxruntime itself) returns what onnxruntime does."""
    model = _tiny(tmp_path / "m.onnx", 2)
    sessions = {}

    class Arr:
        def __init__(self, v):
            self.v = v

        def to_py(self):
            return self.v

    class Ort:
        @staticmethod
        def load(key, data):
            sessions[key] = ort.InferenceSession(bytes(data))
            s = sessions[key]
            return [",".join(i.name for i in s.get_inputs()), ",".join(o.name for o in s.get_outputs())]

        @staticmethod
        def run(key, name, data, dims):
            x = np.frombuffer(bytes(data), np.float32).reshape(dims)
            y = sessions[key].run(None, {name: x})[0]
            return types.SimpleNamespace(data=Arr(memoryview(y.tobytes())), dims=Arr(list(y.shape)))

    js = types.ModuleType("js")
    js.ecgdigOrt = Ort
    ffi = types.ModuleType("pyodide.ffi")
    ffi.run_sync = lambda v: v
    ffi.to_js = lambda v: v
    pyodide = types.ModuleType("pyodide")
    pyodide.ffi = ffi
    monkeypatch.setitem(sys.modules, "js", js)
    monkeypatch.setitem(sys.modules, "pyodide", pyodide)
    monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi)
    real = sys.modules.get("onnxruntime")
    web = _load_web()
    web.install_onnxruntime_shim()
    try:
        shim = sys.modules["onnxruntime"]
        s = shim.InferenceSession(str(model), shim.SessionOptions(), providers=["CPUExecutionProvider"])
        assert [i.name for i in s.get_inputs()] == ["x"]
        x = np.random.default_rng(0).random((2, 3, 20, 30)).astype(np.float32)
        np.testing.assert_array_equal(s.run(None, {"x": x})[0], ort.InferenceSession(str(model)).run(None, {"x": x})[0])
    finally:
        sys.modules["onnxruntime"] = real


def test_process_classical(site):
    """process() natively (classical): every output the page offers, readable."""
    web = _load_web()
    out = web.process(str(site / "sample.jpg"), networks=False)
    s = out["summary"]
    assert s["model"] == "classical" and s["layout"] == "3x4+1" and len(s["leads"]) == 12
    assert s["rotation"] == 0
    assert all(lead["seconds"] > 0 for lead in s["leads"])
    assert out["csv"].startswith("t,I,II,III")
    json.loads(out["json"])
    assert out["printout_png"][:8] == b"\x89PNG\r\n\x1a\n" and out["overlay_jpg"][:2] == b"\xff\xd8"
    assert out["wfdb_hea"].startswith("ecg 12 500")
    assert len(out["wfdb_dat"]) == 2 * 12 * 5000


def test_rotation_degrees():
    import cv2

    web = _load_web()
    assert web.rotation_degrees("None") == 0 and web.rotation_degrees(None) == 0
    assert web.rotation_degrees(str(cv2.ROTATE_180)) == 180
    assert web.rotation_degrees(str(cv2.ROTATE_90_CLOCKWISE)) == 90
    assert web.rotation_degrees(str(cv2.ROTATE_90_COUNTERCLOCKWISE)) == -90
    assert web.rotation_degrees("weird") is None
