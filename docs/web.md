# The digitizer in the browser (`web/`)

**Live: <https://fmenegui.com/ecg-classic/>** (GitHub Pages behind the owner's domain; also
`https://fmenegui.github.io/ecg-classic/`, which redirects there).

A static site that reads an ECG image with the default hybrid reader (row network `row-step1` +
page network `page-v3`, both public in `fmenegui/ecgdig-models`) **entirely in the visitor's
browser**: Python, NumPy, SciPy, OpenCV and scikit-image run in WebAssembly through
[Pyodide](https://pyodide.org), the two networks through
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/). The image is never uploaded; the site
needs no server, only static hosting (GitHub Pages).

The visitor gets: the 12 leads as CSV, JSON (the reading's metadata) and WFDB (`.hea` + 16-bit
`.dat`); a clean redrawn printout (25 mm/s, 10 mm/mV, 3x4 + lead II, PNG); the straightened page
with the traced signals (JPG); the layout, speed, gain, rotation, the page's quality score and, per
lead, the seconds read, a score and the reader's flags. PT/EN. The classical reader (no network
download) is a switch.

## How it fits together

| File | Role |
|---|---|
| `web/static/index.html`, `app.js`, `style.css` | the page: picks the image (file, drag and drop, paste; JPG/PNG/BMP/WebP pass through unchanged, other formats the browser opens become PNG), shows progress and results |
| `web/static/coi-sw.js` | a service worker that adds the COOP/COEP headers GitHub Pages cannot send: with cross-origin isolation, ONNX Runtime Web runs the networks on several threads (sample page, 2 vCPU: networks 235 → 134 s) |
| `web/worker.js` | the module worker: loads Pyodide and its packages, unpacks `ecgdig.zip` into `/app`, writes the fonts and the networks into Pyodide's file system, runs the reading |
| `web/ecgdig_web.py` | the Python side: an `onnxruntime` stand-in whose sessions call ONNX Runtime Web and wait with JSPI (`pyodide.ffi.run_sync`), so `ecgdig` runs unchanged; `process()` returns every output |
| `ecgdig/export.py` | CSV, JSON, WFDB and the redrawn printout (also used by the CLI) |
| `web/build.py` | assembles the site (below) |
| `.github/workflows/web.yml` | builds the site from the public releases and deploys it to GitHub Pages |
| `tests/test_web.py` | the build, the onnxruntime stand-in against onnxruntime, the numbers duplicated in JavaScript (via Node), `process()` natively |

`web/build.py` puts into the site: the page, the worker, `ecgdig/*.py` + `ecgdig_web.py` as a zip;
the TrueType fonts `ecgdig/ocr.py` draws its lead-label templates with (copied from this machine and
written at the same Linux paths inside Pyodide, so the label reader behaves as natively; 11 files,
13 MB); the networks converted to float16 with float32 inputs and outputs (48 MB each instead of
98 MB; readings equal to float32 within float16 rounding, diary §14); a synthetic sample page from
`ecgdig/synth.py` (no patient, no dataset image); and `config.json` (runtime URLs, packages, fonts,
model URLs with a cache key from their hashes, the row network's `row.json`, and the self-test
reference below). Pyodide 314.0.8 and ONNX Runtime Web 1.31.1 come from jsDelivr, or from local
copies with `--local-runtime`.

**WebGPU, guarded.** When the browser offers WebGPU, the worker first runs each network on a fixed
input (`selftest_input()` in `build.py`, rebuilt identically in `worker.js`; checked by a test) and
compares 512 output values with the CPU reference stored by the build; if the relative RMS error is
above 3% it drops the GPU session and uses the CPU. Reason: with Chrome's software GPU
(SwiftShader) the float16 kernels raised validation errors but returned garbage instead of failing,
and the page then read badly (page quality 0.29 instead of 0.96). The GPU path has **not yet been
checked on a real GPU**; the summary says which one ran (`networks … s, GPU/CPU`), and `?webgpu=0`
in the URL forces the CPU.

Browser support: JSPI (`WebAssembly.Suspending`) is needed, i.e. Chrome or Edge 137 or later on a
computer. Firefox and Safari are told so by the page. Phones would likely run out of memory or
time.

## Build and test locally

```bash
# models: the public releases (benchmarks/fetch_model.sh release:row-step1 DIR, release:page-v3 DIR)
python web/build.py --out site --row-model row.onnx --row-meta row.json --page-model page_best.onnx
# offline, with local runtime copies (a Pyodide "full" distribution, onnxruntime-web's dist/)
python web/build.py --out site ... --local-runtime PYODIDE_DIR ORT_DIST_DIR
python -m http.server -d site 8000     # http://localhost:8000 (localhost counts as a secure context)
pytest tests/test_web.py
```

## Publish

First published Dec 1, 2026 (web.yml run 46782727044). One-time, by the owner (done): **Settings → Pages → Source: GitHub Actions**. Then run `web.yml` by hand
(`gh workflow run web.yml`); with the repository variable `WEB_AUTO_DEPLOY=1` every push to `main`
that touches `ecgdig/` or `web/` redeploys. The workflow pins the sha256 of the default networks.
Site size ~110 MB (two 48 MB networks; GitHub Pages allows 1 GB and ~100 GB of traffic a month, about
1,000 first visits; the networks are cached by the browser after the first visit).

## Measured (Dec 1, headless Chrome 153 on this session's 2-vCPU machine; diary §15)

| Page | Reader | Browser | Native (same machine) | Browser vs native |
|---|---|---|---|---|
| synthetic sample | classical | 56 s, one thread | 11 s | SNR vs truth 22.2 dB (native 22.0 dB with OpenCV 5.0, 18.7 dB with OpenCV 4.11) |
| synthetic sample | hybrid | 303 s (networks 235 s), one thread; 202-225 s (networks 134-150 s) with two threads | 38 s | SNR vs truth 26.0 dB (native 25.7 dB); browser vs native 32.8 dB |
| LITFL 0002 | hybrid | 164 s (networks 124 s), two threads, native run in parallel | 55 s (in parallel) | NaN mask and layout equal; browser vs native 37.6 dB |

Loading takes ~18 s (Pyodide and packages ~30 MB, cached by the browser afterwards) plus the
networks' download on the first hybrid reading. The readings are not bit-identical to the native
ones (WebAssembly arithmetic, OpenCV 4.11 in Pyodide against 5.0 natively, float16 networks); the
differences are of the size seen between native library versions, and both match the truth equally
on the synthetic page. The networks dominate the time on the CPU; a machine with more cores, or a
working WebGPU, cuts it.
