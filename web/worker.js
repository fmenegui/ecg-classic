// The web digitizer's worker: Pyodide (Python in WebAssembly) runs ecgdig, onnxruntime-web runs its
// networks. Messages in: {type: "init"} and {type: "read", file, name, networks}. Messages out:
// {type: "progress", stage, ...}, {type: "ready"}, {type: "result", ...}, {type: "error", message}.
// The image and the results never leave this browser.

let cfg = null;
let py = null;
let ort = null;
let modelsReady = false;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function fetchCached(url, label) {
  // the networks are ~48 MB each: keep them in the Cache Storage after the first visit
  let cache = null;
  try { cache = await caches.open("ecgdig-models-v1"); } catch { cache = null; }
  let resp = cache ? await cache.match(url) : null;
  if (!resp) {
    resp = await fetch(url);
    if (!resp.ok) throw new Error(`${url}: HTTP ${resp.status}`);
    const total = Number(resp.headers.get("content-length")) || 0;
    const reader = resp.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      post({ type: "progress", stage: "models", label, loaded: got, total });
    }
    const blob = new Blob(parts);
    if (cache) { try { await cache.put(url, new Response(blob)); } catch { /* storage full: fine */ } }
    return new Uint8Array(await blob.arrayBuffer());
  }
  return new Uint8Array(await resp.arrayBuffer());
}

function selfTestInput([, c, h, w]) {
  // the same numbers as web/build.py selftest_input()
  const x = new Float32Array(c * h * w);
  let i = 0;
  for (let k = 0; k < c; k++) for (let y = 0; y < h; y++) for (let j = 0; j < w; j++) {
    x[i++] = 0.5 + 0.4 * Math.sin(0.07 * j + 0.11 * y + k);
  }
  return x;
}

async function gpuAgrees(session, ref) {
  // a GPU session must reproduce the CPU's outputs on a fixed input (within float16 rounding)
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", selfTestInput(ref.shape), ref.shape) });
  const y = await out[session.outputNames[0]].getData();
  let se = 0;
  ref.index.forEach((ix, n) => { const d = y[ix] - ref.values[n]; se += d * d; });
  const rel = Math.sqrt(se / ref.index.length) / Math.max(ref.std, 1e-6);
  return { ok: Number.isFinite(rel) && rel < 0.03, rel };
}

async function init(config) {
  cfg = config;
  for (const k of ["pyodideUrl", "ortUrl", "appUrl", "rowModelUrl", "pageModelUrl"]) {
    cfg[k] = new URL(cfg[k] || "./", self.location.href).href;  // relative to the site
  }
  post({ type: "progress", stage: "runtime" });
  if (typeof WebAssembly.Suspending !== "function") {
    throw new Error("JSPI");  // the page explains: a recent Chrome or Edge is needed
  }
  ort = await import(cfg.ortUrl + "ort.min.mjs");
  ort.env.wasm.wasmPaths = cfg.ortUrl;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.logLevel = "error";
  const { loadPyodide } = await import(cfg.pyodideUrl + "pyodide.mjs");
  py = await loadPyodide({ indexURL: cfg.pyodideUrl });
  post({ type: "progress", stage: "packages" });
  await py.loadPackage(cfg.packages);
  const zip = await (await fetch(cfg.appUrl + "ecgdig.zip")).arrayBuffer();
  py.unpackArchive(zip, "zip", { extractDir: "/app" });
  // the lead-label reader draws its templates with these fonts, at the paths it has on Linux
  await Promise.all(cfg.fonts.map(async ([url, path]) => {
    const r = await fetch(cfg.appUrl + url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    py.FS.writeFile(path, new Uint8Array(await r.arrayBuffer()));
  }));
  self.ecgdigOrt = {
    sessions: new Map(),
    async load(key, bytes) {
      let s = this.sessions.get(key);
      if (!s) {
        s = null;
        const ref = (cfg.selftest || {})[/page/.test(key) ? "page" : "row"];
        if (cfg.webgpu && navigator.gpu && ref) {
          try {
            s = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"] });
            const check = await gpuAgrees(s, ref);
            if (!check.ok) {
              console.warn(`WebGPU disagrees with the CPU on ${key} (rel. error ${check.rel}): using the CPU`);
              await s.release();
              s = null;
            } else {
              this.backend = "webgpu";
            }
          } catch (e) {
            console.warn("WebGPU unavailable, using the CPU:", e && e.message);
          }
        }
        if (!s) {
          s = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
          this.backend = this.backend === "webgpu" ? "webgpu+wasm" : "wasm";
        }
        this.sessions.set(key, s);
      }
      return [s.inputNames.join(","), s.outputNames.join(",")];
    },
    ms: 0,
    calls: 0,
    backend: "",
    async run(key, name, data, dims) {
      const s = this.sessions.get(key);
      const t0 = performance.now();
      const out = await s.run({ [name]: new ort.Tensor("float32", data, dims) });
      this.ms += performance.now() - t0;
      this.calls += 1;
      const t = out[s.outputNames[0]];
      const res = { data: t.data, dims: Array.from(t.dims) };
      if (t.dispose) setTimeout(() => t.dispose(), 0);
      return res;
    },
  };
  await py.runPythonAsync(`
import sys
sys.path.insert(0, "/app")
import ecgdig_web
ecgdig_web.install_onnxruntime_shim()
import ecgdig
`);
  post({ type: "ready" });
}

async function ensureModels() {
  if (modelsReady) return;
  py.FS.mkdirTree("/models");
  const files = [
    ["row.onnx", cfg.rowModelUrl, "row"],
    ["page.onnx", cfg.pageModelUrl, "page"],
  ];
  for (const [name, url, label] of files) {
    py.FS.writeFile("/models/" + name, await fetchCached(url, label));
  }
  py.FS.writeFile("/models/row.json", JSON.stringify(cfg.rowMeta));
  modelsReady = true;
}

async function read(msg) {
  if (msg.networks) await ensureModels();
  post({ type: "progress", stage: "reading" });
  self.ecgdigOrt.ms = 0;
  self.ecgdigOrt.calls = 0;
  const ext = (msg.name.match(/\.(png|jpe?g|bmp|tiff?|webp)$/i) || [".png"])[0].toLowerCase();
  const path = "/in/page" + ext;
  py.FS.mkdirTree("/in");
  py.FS.writeFile(path, new Uint8Array(msg.file));
  py.globals.set("_in_path", path);
  py.globals.set("_in_networks", !!msg.networks);
  await py.runPythonAsync("_out = ecgdig_web.process(_in_path, _in_networks)");
  const out = py.globals.get("_out");
  const get = (k) => out.get(k);
  const bytes = (k) => { const b = get(k); const v = b.toJs(); b.destroy(); return v; };
  const result = {
    type: "result",
    summary: JSON.parse(JSON.stringify(get("summary").toJs({ dict_converter: Object.fromEntries }))),
    csv: get("csv"),
    json: get("json"),
    wfdbHea: get("wfdb_hea"),
    wfdbDat: bytes("wfdb_dat"),
    printoutPng: bytes("printout_png"),
    overlayJpg: bytes("overlay_jpg"),
  };
  result.summary.network_seconds = Math.round(self.ecgdigOrt.ms / 100) / 10;
  result.summary.network_calls = self.ecgdigOrt.calls;
  result.summary.backend = self.ecgdigOrt.backend;
  out.destroy();
  py.FS.unlink(path);
  post(result, [result.wfdbDat.buffer, result.printoutPng.buffer, result.overlayJpg.buffer]);
}

self.onmessage = async (e) => {
  try {
    if (e.data.type === "init") await init(e.data.config);
    else if (e.data.type === "read") await read(e.data);
  } catch (err) {
    post({ type: "error", message: String((err && err.message) || err).slice(-1500) });
  }
};
