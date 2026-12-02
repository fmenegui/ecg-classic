// The page: picks the image, talks to the worker (worker.js), shows the results. Nothing is uploaded.

const T = {
  en: {
    code: "Code", title: "Paper ECG to digital signal",
    lead: "Drop a photo or scan of a 12-lead ECG. You get the signal of every lead (CSV, JSON, WFDB) and a clean redrawn printout.",
    private: "Runs entirely in your browser. The image never leaves your device.",
    drop: "Drop an ECG image here, paste it, or click to choose",
    dropSub: "JPG, PNG, WebP or BMP. A photo straight from the phone works.",
    mode: "Reader", hybrid: "Hybrid", hybridHint: "best quality; downloads two networks (~96 MB) once",
    classical: "Classical", classicalHint: "no download, faster, less accurate on photos",
    sample: "Try a synthetic example", redrawn: "Redrawn ECG",
    redrawnHint: "Standard print: 25 mm/s, 10 mm/mV, rows I/aVR/V1/V4, II/aVL/V2/V5, III/aVF/V3/V6 and a long lead II. Gaps are parts the reader did not find on the page.",
    overlay: "What was read", overlayHint: "The traced signals drawn over the straightened page.",
    summary: "Summary", lead_: "Lead", seconds: "Seconds", score: "Quality", flags: "Notes",
    aboutTitle: "About",
    about1: "ecgdig is an open-source ECG digitizer for any sheet layout, grid and device. The hybrid reader is the classical pipeline plus two small networks: one finds the rows and columns of the page, one traces each row. The networks were trained on synthetic pages and on the training images of the PhysioNet/Kaggle ECG digitization challenge; the evaluation sets were never used for training.",
    about2: "The whole reader (Python, OpenCV, SciPy) runs here in WebAssembly through Pyodide, and the networks through ONNX Runtime Web. A page takes one to a few minutes, depending on your computer. It needs a recent Chrome or Edge on a computer.",
    disclaimer: "Research software. Not a medical device: do not use it for diagnosis or treatment decisions. Always check the redrawn ECG against the original.",
    s_runtime: "Starting Python in the browser", s_packages: "Loading the scientific libraries",
    s_models: "Downloading the networks (only the first time)", s_reading: "Reading the ECG", s_waiting: "Waiting for the reader to start",
    h_runtime: "About 30 MB, kept by the browser for the next visits.", h_models: "Kept by the browser: the next visits skip this.",
    h_reading: "Straightening the page, finding the grid, the rows and the leads, tracing every lead. Usually 1 to 5 min.",
    f_layout: "Layout", f_speed: "Paper speed", f_gain: "Gain", f_duration: "Duration", f_rotation: "Rotation", f_score: "Page quality", f_time: "Read in", f_model: "Reader", f_net: "networks",
    dl_csv: "CSV", dl_json: "JSON", dl_wfdb: "WFDB (.hea + .dat)", dl_png: "Printout PNG", dl_jpg: "Overlay JPG",
    e_jspi: "This browser cannot run the reader. Please use a recent Chrome or Edge (version 137 or later) on a computer.",
    e_image: "This file could not be opened as an image.", e_generic: "Something went wrong while reading:",
    missing: "not found",
  },
  pt: {
    code: "Código", title: "ECG de papel para sinal digital",
    lead: "Solte uma foto ou digitalização de um ECG de 12 derivações. Você recebe o sinal de cada derivação (CSV, JSON, WFDB) e o traçado redesenhado e limpo.",
    private: "Roda inteiramente no seu navegador. A imagem não sai do seu aparelho.",
    drop: "Solte aqui a imagem do ECG, cole, ou clique para escolher",
    dropSub: "JPG, PNG, WebP ou BMP. Uma foto direto do celular serve.",
    mode: "Leitor", hybrid: "Híbrido", hybridHint: "melhor qualidade; baixa duas redes (~96 MB) uma única vez",
    classical: "Clássico", classicalHint: "sem download, mais rápido, menos preciso em fotos",
    sample: "Testar com um exemplo sintético", redrawn: "ECG redesenhado",
    redrawnHint: "Impressão padrão: 25 mm/s, 10 mm/mV, linhas I/aVR/V1/V4, II/aVL/V2/V5, III/aVF/V3/V6 e um DII longo. Lacunas são trechos que o leitor não encontrou na página.",
    overlay: "O que foi lido", overlayHint: "Os sinais traçados desenhados sobre a página endireitada.",
    summary: "Resumo", lead_: "Derivação", seconds: "Segundos", score: "Qualidade", flags: "Observações",
    aboutTitle: "Sobre",
    about1: "O ecgdig é um digitalizador de ECG de código aberto para qualquer formato de folha, grade e aparelho. O leitor híbrido é o método clássico mais duas redes pequenas: uma acha as linhas e colunas da página, outra traça cada linha. As redes foram treinadas com páginas sintéticas e com as imagens de treino do desafio PhysioNet/Kaggle de digitalização de ECG; os conjuntos de avaliação nunca entraram no treino.",
    about2: "O leitor inteiro (Python, OpenCV, SciPy) roda aqui em WebAssembly pelo Pyodide, e as redes pelo ONNX Runtime Web. Uma página leva de um a alguns minutos, conforme o computador. Precisa de um Chrome ou Edge recente num computador.",
    disclaimer: "Software de pesquisa. Não é um dispositivo médico: não use para diagnóstico nem decisão de tratamento. Confira sempre o ECG redesenhado com o original.",
    s_runtime: "Iniciando o Python no navegador", s_packages: "Carregando as bibliotecas científicas",
    s_models: "Baixando as redes (só na primeira vez)", s_reading: "Lendo o ECG", s_waiting: "Esperando o leitor iniciar",
    h_runtime: "Cerca de 30 MB, guardados pelo navegador para as próximas visitas.", h_models: "Guardadas pelo navegador: as próximas visitas pulam esta etapa.",
    h_reading: "Endireitando a página, achando a grade, as linhas e as derivações, traçando cada derivação. Em geral de 1 a 5 min.",
    f_layout: "Formato", f_speed: "Velocidade", f_gain: "Ganho", f_duration: "Duração", f_rotation: "Rotação", f_score: "Qualidade da página", f_time: "Lido em", f_model: "Leitor", f_net: "redes",
    dl_csv: "CSV", dl_json: "JSON", dl_wfdb: "WFDB (.hea + .dat)", dl_png: "PNG do traçado", dl_jpg: "JPG sobreposto",
    e_jspi: "Este navegador não consegue rodar o leitor. Use um Chrome ou Edge recente (versão 137 ou mais nova) num computador.",
    e_image: "Não foi possível abrir este arquivo como imagem.", e_generic: "Algo deu errado na leitura:",
    missing: "não achada",
  },
};

let lang = (localStorage.getItem("ecgdig-lang") || navigator.language || "en").toLowerCase().startsWith("pt") ? "pt" : "en";
const t = (k) => T[lang][k] ?? T.en[k] ?? k;
const $ = (id) => document.getElementById(id);

function applyLang() {
  document.documentElement.lang = lang === "pt" ? "pt-BR" : "en";
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-html]")) el.textContent = t(el.dataset.i18nHtml);
  $("lang").textContent = lang === "pt" ? "EN" : "PT";
  if (lastResult) showResult(lastResult, false);
}
$("lang").onclick = () => {
  lang = lang === "pt" ? "en" : "pt";
  try { localStorage.setItem("ecgdig-lang", lang); } catch { /* private mode */ }
  applyLang();
};

// ---- worker ----
let worker = null, ready = false, pending = null, busy = false, cfg = null, lastResult = null, failed = null;
let t0 = 0, timer = null, stage = "", barPct = 0, creep = null;
const urls = [];

function setStage(s, pct, hint) {
  stage = s;
  $("stage").textContent = t("s_" + s);
  $("stageHint").textContent = hint ? t(hint) : "";
  setBar(pct);
}
function setBar(p) { barPct = p; $("bar").style.width = p.toFixed(1) + "%"; }
function startClock() {
  t0 = performance.now();
  clearInterval(timer);
  timer = setInterval(() => { $("clock").textContent = ((performance.now() - t0) / 1000).toFixed(0) + " s"; }, 500);
}
function showError(msg) {
  busy = false;
  if (!ready) failed = msg;  // the reader could not start: every later try shows this again
  clearInterval(timer); clearInterval(creep);
  $("progress").classList.add("hidden");
  $("error").textContent = msg;
  $("error").classList.remove("hidden");
  setInputs(true);
}
function setInputs(on) {
  for (const el of document.querySelectorAll("#input input, #input button")) el.disabled = !on;
}

async function isolate() {
  // threads for the networks need cross-origin isolation; GitHub Pages cannot send the headers, so a
  // service worker adds them (coi-sw.js) and the page reloads once under its control
  if (self.crossOriginIsolated || !("serviceWorker" in navigator) || !window.isSecureContext) return false;
  try {
    await navigator.serviceWorker.register("coi-sw.js");
    await navigator.serviceWorker.ready;
  } catch { return false; }
  if (!navigator.serviceWorker.controller && !sessionStorage.getItem("ecgdig-coi-reload")) {
    sessionStorage.setItem("ecgdig-coi-reload", "1");
    location.reload();
    return true;
  }
  return false;
}

async function startWorker() {
  cfg = await (await fetch("config.json")).json();
  if (cfg.isolate !== false && (await isolate())) return;  // reloading
  const q = new URLSearchParams(location.search);
  if (q.has("webgpu")) cfg.webgpu = q.get("webgpu") === "1";  // ?webgpu=0 forces the CPU path
  $("version").textContent = `ecgdig ${cfg.version} · ${cfg.models.row} + ${cfg.models.page}`;
  if (typeof WebAssembly.Suspending !== "function") { showError(t("e_jspi")); setInputs(false); return; }
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = (e) => onMessage(e.data);
  worker.onerror = (e) => showError(t("e_generic") + " " + (e.message || e));
  worker.postMessage({ type: "init", config: cfg });
}

function onMessage(m) {
  if (m.type === "progress") {
    if (!busy) return;  // the runtime loads in the background before the first image
    if (m.stage === "runtime") setStage("runtime", 3, "h_runtime");
    else if (m.stage === "packages") setStage("packages", 12, "h_runtime");
    else if (m.stage === "models") {
      const frac = m.total ? m.loaded / m.total : 0;
      const base = m.label === "row" ? 0 : 0.5;
      if (stage !== "models") setStage("models", 30, "h_models");
      setBar(30 + 40 * (base + frac / 2));
    } else if (m.stage === "reading") {
      setStage("reading", 72, "h_reading");
      clearInterval(creep);
      creep = setInterval(() => setBar(barPct + (97 - barPct) * 0.01), 500);
    }
  } else if (m.type === "ready") {
    ready = true;
    if (pending) { const p = pending; pending = null; send(p); }
  } else if (m.type === "result") {
    busy = false;
    clearInterval(timer); clearInterval(creep);
    setBar(100);
    $("progress").classList.add("hidden");
    setInputs(true);
    lastResult = m;
    showResult(m);
  } else if (m.type === "error") {
    showError(m.message === "JSPI" ? t("e_jspi") : t("e_generic") + "\n" + m.message);
  }
}

function send(job) {
  setStage(job.networks ? "models" : "reading", 25, job.networks ? "h_models" : "h_reading");
  worker.postMessage({ type: "read", file: job.bytes, name: job.name, networks: job.networks }, [job.bytes]);
}

// ---- image in ----
const DIRECT = /\.(png|jpe?g|bmp|webp)$/i;
const MAX_PIXELS = 30e6;

async function prepare(file) {
  // JPG/PNG/BMP/WebP go in as they are (OpenCV reads them and their EXIF rotation, like the native
  // reader); anything else the browser can open (HEIC on Safari, AVIF, GIF...) becomes a PNG, as do
  // pictures too big for the browser's memory.
  const name = file.name || "image.png";
  let bmp = null;
  try { bmp = await createImageBitmap(file); } catch { bmp = null; }
  if (!bmp) throw new Error(t("e_image"));
  const big = bmp.width * bmp.height > MAX_PIXELS;
  if (DIRECT.test(name) && !big) { bmp.close(); return { bytes: await file.arrayBuffer(), name }; }
  const s = big ? Math.sqrt(MAX_PIXELS / (bmp.width * bmp.height)) : 1;
  const c = new OffscreenCanvas(Math.round(bmp.width * s), Math.round(bmp.height * s));
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  const blob = await c.convertToBlob({ type: "image/png" });
  return { bytes: await blob.arrayBuffer(), name: "image.png" };
}

async function run(file) {
  if (failed) { showError(failed); return; }
  if (busy || !worker) return;
  $("error").classList.add("hidden");
  let job;
  try { job = await prepare(file); } catch (e) { showError(e.message); return; }
  job.networks = document.querySelector("input[name=mode]:checked").value === "hybrid";
  busy = true;
  setInputs(false);
  $("progress").classList.remove("hidden");
  startClock();
  if (ready) send(job);
  else { pending = job; setStage("waiting", 2, "h_runtime"); }
}

$("file").onchange = (e) => { if (e.target.files[0]) run(e.target.files[0]); e.target.value = ""; };
const drop = $("drop");
for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) run(f); });
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) { const f = item.getAsFile(); run(new File([f], "pasted.png", { type: f.type })); }
});
$("sample").onclick = async () => {
  const b = await (await fetch("sample.jpg")).blob();
  run(new File([b], "sample.jpg", { type: "image/jpeg" }));
};

// ---- results ----
function fmt(v, unit, d = 1) { return v == null || Number.isNaN(v) ? "–" : `${Number(v).toFixed(d)}${unit}`; }

function showResult(m, scroll = true) {
  for (const u of urls.splice(0)) URL.revokeObjectURL(u);
  const url = (data, type) => { const u = URL.createObjectURL(new Blob([data], { type })); urls.push(u); return u; };
  const png = url(m.printoutPng, "image/png");
  const jpg = url(m.overlayJpg, "image/jpeg");
  $("printout").src = png;
  $("overlay").src = jpg;
  const s = m.summary;
  $("printout").alt = t("redrawn");
  $("overlay").alt = t("overlay");

  const dl = $("downloads");
  dl.replaceChildren();
  const add = (label, href, file, primary) => {
    const a = document.createElement("a");
    a.textContent = label; a.href = href; a.download = file;
    if (primary) a.className = "primary";
    dl.append(a);
  };
  add(t("dl_csv"), url(m.csv, "text/csv"), "ecg.csv", true);
  add(t("dl_json"), url(m.json, "application/json"), "ecg.json");
  const hea = url(m.wfdbHea, "text/plain"), dat = url(m.wfdbDat, "application/octet-stream");
  const w = document.createElement("a");
  w.textContent = t("dl_wfdb"); w.href = "#";
  w.onclick = (e) => {
    e.preventDefault();
    for (const [h, f] of [[hea, "ecg.hea"], [dat, "ecg.dat"]]) {
      const a = document.createElement("a"); a.href = h; a.download = f; a.click();
    }
  };
  dl.append(w);
  add(t("dl_png"), png, "ecg-printout.png");
  add(t("dl_jpg"), jpg, "ecg-overlay.jpg");

  const facts = [
    ["f_layout", s.layout],
    ["f_speed", fmt(s.speed, " mm/s", 0)],
    ["f_gain", fmt(s.gain, " mm/mV", 0)],
    ["f_duration", fmt(s.duration, " s", 1)],
    ["f_rotation", s.rotation == null ? "–" : `${s.rotation}°`],
    ["f_score", s.page_score == null ? "–" : s.page_score.toFixed(2)],
    ["f_model", t(s.model)],
    ["f_time", fmt(s.seconds, " s", 0) + (s.network_calls ? ` (${t("f_net")} ${fmt(s.network_seconds, " s", 0)}, ${s.backend === "webgpu" ? "GPU" : "CPU"})` : "")],
  ];
  const dlEl = $("facts");
  dlEl.replaceChildren();
  for (const [k, v] of facts) {
    const dt = document.createElement("dt"); dt.textContent = t(k);
    const dd = document.createElement("dd"); dd.textContent = String(v);
    dlEl.append(dt, dd);
  }
  const tb = $("leads").querySelector("tbody");
  tb.replaceChildren();
  for (const l of s.leads) {
    const tr = document.createElement("tr");
    const cells = [l.name, l.seconds > 0 ? l.seconds.toFixed(1) : t("missing"), l.score == null ? "–" : l.score.toFixed(2), l.flags.join(", ")];
    cells.forEach((c, i) => {
      const td = document.createElement("td"); td.textContent = c;
      if (i === 1 && !(l.seconds > 0)) td.className = "miss";
      tr.append(td);
    });
    tb.append(tr);
  }
  $("result").classList.remove("hidden");
  if (scroll) $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

applyLang();
startWorker().catch((e) => showError(t("e_generic") + " " + e.message));
