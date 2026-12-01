"""Assemble the in-browser digitizer (a static site) into one folder.

    python web/build.py --out site --row-model row.onnx --row-meta row.json --page-model page.onnx
    python web/build.py --out site ... --local-runtime PYODIDE_DIR ORT_DIST_DIR   # offline tests

The site holds the page (web/static), the worker, ecgdig as a zip that Pyodide unpacks, the fonts
the lead-label reader draws its templates with (ecgdig/ocr.py: the same files as on Linux, so the
browser reads like the native reader), the two networks in float16 (half the download; the readings
match float32, docs/experiments-log.md §14) and config.json. Pyodide and onnxruntime-web come from
the jsDelivr CDN unless --local-runtime copies them into the site.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PYODIDE_VERSION = "314.0.8"
ORT_VERSION = "1.31.1"
PYODIDE_CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
ORT_CDN = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
# the Pyodide packages ecgdig imports (pyproject.toml's dependencies, by their Pyodide names)
PACKAGES = ["numpy", "scipy", "opencv-python", "scikit-image", "pillow"]
# the files of the Pyodide distribution the worker loads (with --local-runtime)
ORT_FILES = [
    "ort.min.mjs",
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm",
]  # what ort.min.mjs loads
PYODIDE_CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]


def ecgdig_zip(dst: Path) -> list[str]:
    """ecgdig's Python sources plus web/ecgdig_web.py, as the zip Pyodide unpacks into /app."""
    names = []
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "ecgdig").glob("*.py")):
            z.write(p, f"ecgdig/{p.name}")
            names.append(f"ecgdig/{p.name}")
        z.write(WEB / "ecgdig_web.py", "ecgdig_web.py")
        names.append("ecgdig_web.py")
    return names


def font_files() -> list[tuple[str, Path]]:
    """(path in the browser's file system, local file) of every font ecgdig/ocr.py would use here."""
    sys.path.insert(0, str(ROOT))
    from ecgdig import ocr

    return [(p, Path(p)) for p in ocr._font_paths()]


def lock_closure(lock: dict, names: list[str]) -> list[str]:
    """The packages `names` need, by the Pyodide lock file's dependency lists."""
    norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()  # noqa: E731  (PEP 503 names)
    pk = {norm(k): k for k in lock["packages"]}
    seen: list[str] = []
    todo = [norm(n) for n in names]
    while todo:
        n = todo.pop()
        if pk[n] in seen:
            continue
        seen.append(pk[n])
        todo += [norm(d) for d in lock["packages"][pk[n]].get("depends", [])]
    return sorted(seen)


def copy_pyodide(src: Path, dst: Path) -> int:
    """The Pyodide core files and the wheels of PACKAGES and their dependencies."""
    dst.mkdir(parents=True, exist_ok=True)
    lock = json.loads((src / "pyodide-lock.json").read_text())
    files = list(PYODIDE_CORE)
    for n in lock_closure(lock, PACKAGES):
        files.append(lock["packages"][n]["file_name"])
    size = 0
    for f in files:
        shutil.copy2(src / f, dst / f)
        size += (dst / f).stat().st_size
    return size


def copy_ort(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    size = 0
    for f in ORT_FILES:
        shutil.copy2(src / f, dst / f)
        size += (dst / f).stat().st_size
    return size


def half(src: Path, dst: Path, fp16: bool) -> None:
    """Copy a network, in float16 when asked (inputs and outputs stay float32)."""
    if not fp16:
        shutil.copy2(src, dst)
        return
    import onnx
    from onnxconverter_common import float16

    m = onnx.load(str(src))
    if any(t.data_type == onnx.TensorProto.FLOAT16 for t in m.graph.initializer):
        shutil.copy2(src, dst)  # already float16
        return
    onnx.save(float16.convert_float_to_float16(m, keep_io_types=True), str(dst))


SELFTEST_SHAPE = (1, 3, 128, 256)
SELFTEST_POINTS = 512


def selftest_input():
    """The fixed input the worker rebuilds in JavaScript (worker.js selfTestInput)."""
    import numpy as np

    _, c, h, w = SELFTEST_SHAPE
    cc, yy, xx = np.meshgrid(np.arange(c), np.arange(h), np.arange(w), indexing="ij")
    return (0.5 + 0.4 * np.sin(0.07 * xx + 0.11 * yy + cc))[None].astype(np.float32)


def selftest(model: Path) -> dict:
    """Reference outputs of a network on selftest_input(), on the CPU. The worker checks a GPU
    (WebGPU) session against them and falls back to the CPU when it disagrees: some GPUs and drivers
    run the float16 kernels wrongly without raising an error."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: selftest_input()})[0].ravel()
    idx = np.linspace(0, y.size - 1, SELFTEST_POINTS).round().astype(int)
    return dict(
        shape=list(SELFTEST_SHAPE), index=idx.tolist(), values=[round(float(v), 5) for v in y[idx]], std=float(y.std())
    )


def sample(dst: Path, seed: int = 7) -> None:
    """A synthetic photographed page from ecgdig's own renderer (no patient, no dataset image)."""
    import cv2
    import numpy as np

    from ecgdig import synth

    rng = np.random.default_rng(seed)
    sig = synth.synth_signals(rng)
    img, _shown, _meta = synth.render(sig, rng, ppmm=8.0, degrade="medium", layout="3x4+1")
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(a) -> dict:
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in (WEB / "static").iterdir():
        shutil.copy2(p, out / p.name)
    shutil.copy2(WEB / "worker.js", out / "worker.js")
    modules = ecgdig_zip(out / "ecgdig.zip")
    sample(out / "sample.jpg")

    fonts = []
    for fs_path, local in font_files():
        rel = "fonts/" + local.parent.name + "/" + local.name
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, out / rel)
        fonts.append([rel, fs_path])

    (out / "models").mkdir()
    half(Path(a.row_model), out / "models" / "row.onnx", a.fp16)
    half(Path(a.page_model), out / "models" / "page.onnx", a.fp16)
    row_meta = json.loads(Path(a.row_meta).read_text())

    if a.local_runtime:
        copy_pyodide(Path(a.local_runtime[0]), out / "runtime" / "pyodide")
        copy_ort(Path(a.local_runtime[1]), out / "runtime" / "ort")
        pyodide_url, ort_url = "runtime/pyodide/", "runtime/ort/"
    else:
        pyodide_url, ort_url = PYODIDE_CDN, ORT_CDN

    # bump the cache key whenever a network changes, so returning visitors download the new one
    tag = sha256(out / "models" / "row.onnx")[:8] + sha256(out / "models" / "page.onnx")[:8]
    config = dict(
        pyodideUrl=pyodide_url,
        ortUrl=ort_url,
        appUrl="",
        packages=PACKAGES,
        fonts=fonts,
        rowModelUrl=f"models/row.onnx?v={tag}",
        pageModelUrl=f"models/page.onnx?v={tag}",
        rowMeta=row_meta,
        models=dict(row=a.row_name, page=a.page_name, fp16=bool(a.fp16)),
        version=a.version,
        webgpu=True,
        isolate=True,
        selftest=dict(row=selftest(out / "models" / "row.onnx"), page=selftest(out / "models" / "page.onnx")),
    )
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / ".nojekyll").write_text("")
    return dict(config=config, modules=modules)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="site")
    ap.add_argument("--row-model", required=True)
    ap.add_argument("--row-meta", required=True, help="the row network's row.json (its xup)")
    ap.add_argument("--page-model", required=True)
    ap.add_argument("--row-name", default="row-step1")
    ap.add_argument("--page-name", default="page-v3")
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--version", default=os.environ.get("GITHUB_SHA", "local")[:12])
    ap.add_argument("--local-runtime", nargs=2, metavar=("PYODIDE_DIR", "ORT_DIST_DIR"))
    a = ap.parse_args(argv)
    r = build(a)
    print(json.dumps(dict(out=a.out, fonts=len(r["config"]["fonts"]), modules=len(r["modules"])), indent=1))


if __name__ == "__main__":
    main()
