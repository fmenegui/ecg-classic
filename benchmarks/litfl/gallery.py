"""LITFL page by page, for several digitizers: one HTML page with a tab per method.

Every one of the 102 LITFL pages (real ECGs from books and websites; no signal truth) gets a card per
method: for ecgdig the rectified page with the extracted trace drawn on top, for the other methods
their 12 output signals redrawn as a 3x4 + II printout (they give no page coordinates). The same
checks are computed for every method from its output:

- read: the method returned a signal for the page (a flat series, the Kaggle notebooks' fallback for
  a page they failed on, counts as not read);
- coverage: fraction of the printed stretch of each lead (from the reference layout) that has a
  value, averaged over the leads;
- closure: |I - II + III| and |aVR + aVL + aVF| relative to the trio's amplitude
  (benchmarks/litfl/crosslead.py), on ecgdig's measurements before its fusion (which enforces both
  laws) and on the other methods' outputs;
- structure (layout, rhythm strips, speed, duration, gain) against the hand-checked reference,
  where the method reports it (ecgdig: all; Open-ECG-Digitizer: the layout; the others assume one
  fixed sheet and report nothing).

    python benchmarks/litfl/gallery.py --out docs/litfl-gallery \\
        --method classical:ecgdig:RUN_DIR --method hybrid:ecgdig:RUN_DIR \\
        --method oed:npz:DIR --method kaggle2:npz:DIR --method kaggle3:npz:DIR --method cinc:npz:DIR

RUN_DIR is the --out of benchmarks/litfl/run.py (results.json, img/, sig/); DIR holds <id>.npz with
`signals` (12 x 5000, 500 Hz, NaN where nothing was read) and optionally `layout`. Writes
index.html (English), index.pt.html (Portuguese), summary.json, img/<method>/<id>.jpg|png and
img/not-read.png;
opens from disk.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import crosslead  # noqa: E402

from ecgdig.layouts import LEADS, LIBRARY  # noqa: E402

METHODS = {  # key -> (label, short description per language)
    "classical": (
        "ecgdig classical",
        {
            "en": "ecgdig with no trained model (default Config).",
            "pt": "ecgdig sem nenhum modelo treinado (Config padrão).",
        },
    ),
    "hybrid": (
        "ecgdig hybrid",
        {
            "en": "ecgdig default with the row network (step 1) and the page network v3.",
            "pt": "ecgdig padrão com a rede de linhas (step 1) e a rede de página v3.",
        },
    ),
    "oed": (
        "Open-ECG-Digitizer",
        {
            "en": "Ahus-AIM: U-Net segmentation, perspective, dewarp, 13 layouts; pages at their own size.",
            "pt": "Ahus-AIM: segmentação por U-Net, perspectiva, dewarp, 13 layouts; páginas no tamanho original.",
        },
    ),
    "kaggle2": (
        "Kaggle 2nd place",
        {
            "en": "takashisomeya (hengck23 base): homography onto the Kaggle sheet, 3x4 + II at fixed rows.",
            "pt": "takashisomeya (base hengck23): homografia para a folha do Kaggle, 3x4 + II em linhas fixas.",
        },
    ),
    "kaggle3": (
        "Kaggle 3rd place",
        {
            "en": "hirotetsu (hengck23 base): the same template stage as the 2nd place.",
            "pt": "hirotetsu (base hengck23): o mesmo estágio de template do 2º lugar.",
        },
    ),
    "cinc": (
        "CinC 2024 winner",
        {
            "en": "ECG-Digitiser (PhysioNet Challenge 2024): nnU-Net segmentation; pages scaled to 2200 x 1700.",
            "pt": "ECG-Digitiser (PhysioNet Challenge 2024): segmentação nnU-Net; páginas escaladas para 2200 x 1700.",
        },
    ),
}

NOT_READ = "img/not-read.png"  # one shared picture for every page a method did not read
OED_LAYOUTS = {"standard_3x4": "3x4", "standard_3x4_with_r1": "3x4+1", "standard_3x4_with_r3": "3x4+3"}

T = {
    "en": dict(
        title="LITFL page by page: six digitizers",
        lede=(
            "Every LITFL page (real ECGs from books and websites) as each digitizer read it. There is no true "
            "signal: the layout, rhythm strips, speed, duration and gain are compared with a hand-checked "
            "reference, and the signal is judged by its internal consistency. ecgdig cards show the rectified "
            "page with the extracted trace on top; the other methods give no page coordinates, so their 12 "
            "output signals are redrawn as a 3x4 + II printout."
        ),
        compare="All methods",
        method="Method",
        read="Pages read",
        layout="Correct layout",
        allok="Layout + speed + duration + gain",
        allok_s="All structure",
        layout_s="Layout",
        rhythm_s="Rhythm strips",
        rhythm="Correct rhythm strips",
        speed="Speed",
        duration="Duration",
        gain="Gain",
        coverage="Coverage (median)",
        limb="Einthoven (median)",
        gold="Goldberger (median)",
        dup="Rhythm II vs grid II (median)",
        sec="Seconds per page",
        na="not reported",
        legend_closure=(
            "<b>Einthoven</b> = |I − II + III| / RMS(I, II, III) and <b>Goldberger</b> = |aVR + aVL + aVF| / RMS: "
            "0 is perfect; below ~0.5 the limb leads agree. For ecgdig they are measured before its fusion (which "
            "enforces both laws), for the other methods on their output."
        ),
        legend_cov=(
            "<b>Coverage</b> = fraction of each lead's printed stretch (from the reference layout) that has a "
            "value. <b>Rhythm II vs grid II</b> = normalized error between the rhythm strip and the grid's II over "
            "the same stretch (ecgdig only). A page a method did not read counts as not read, with coverage 0."
        ),
        all_="All",
        fail="With an error",
        notread="Not read",
        ein="Einthoven > 0.8",
        pages="pages",
        of="of",
        ref="reference",
        got="read",
        source="source",
        none="—",
        src_note="Runs",
        open="open the original page",
        loading="loading the picture…",
        loadfail="the picture did not load: reload the page",
    ),
    "pt": dict(
        title="LITFL imagem a imagem: seis digitalizadores",
        lede=(
            "Cada página do LITFL (ECGs reais de livros e sites) como cada digitalizador a leu. Não existe sinal "
            "verdadeiro: o formato, as tiras de ritmo, a velocidade, a duração e o ganho são comparados com uma "
            "referência conferida à mão, e o sinal é avaliado pela coerência interna. Nos cartões do ecgdig, a "
            "página retificada com o traço extraído por cima; os outros métodos não dão coordenadas na página, "
            "então os 12 sinais que eles devolvem são redesenhados como um traçado 3x4 + DII."
        ),
        compare="Todos os métodos",
        method="Método",
        read="Páginas lidas",
        layout="Formato certo",
        allok="Formato + velocidade + duração + ganho",
        allok_s="Estrutura toda",
        layout_s="Formato",
        rhythm_s="Tiras de ritmo",
        rhythm="Tiras de ritmo certas",
        speed="Velocidade",
        duration="Duração",
        gain="Ganho",
        coverage="Cobertura (mediana)",
        limb="Einthoven (mediana)",
        gold="Goldberger (mediana)",
        dup="DII ritmo × grade (mediana)",
        sec="Segundos por página",
        na="não informa",
        legend_closure=(
            "<b>Einthoven</b> = |I − II + III| / RMS(I, II, III) e <b>Goldberger</b> = |aVR + aVL + aVF| / RMS: "
            "0 é perfeito; abaixo de ~0,5 as derivações de membros concordam. No ecgdig são medidos antes da fusão "
            "(que impõe as duas leis); nos outros métodos, na saída."
        ),
        legend_cov=(
            "<b>Cobertura</b> = fração do trecho impresso de cada derivação (pelo formato de referência) que tem "
            "valor. <b>DII ritmo × grade</b> = erro normalizado entre a tira de ritmo e o DII da grade no mesmo "
            "trecho (só ecgdig). Página que o método não leu conta como não lida, com cobertura 0."
        ),
        all_="Todas",
        fail="Com erro",
        notread="Não lida",
        ein="Einthoven > 0,8",
        pages="páginas",
        of="de",
        ref="referência",
        got="lido",
        source="fonte",
        none="—",
        src_note="Execuções",
        open="abrir a página original",
        loading="carregando a imagem…",
        loadfail="a imagem não carregou: recarregue a página",
    ),
}


# ----------------------------------------------------------------------------- measurements
def expected_fraction(layout):
    rows = LIBRARY.get(layout or "")
    if rows is None:
        return None
    frac = np.zeros(len(LEADS))
    for row in rows:
        for nm in row:
            b = nm.lstrip("-")
            if b in LEADS:
                frac[LEADS.index(b)] = min(1.0, frac[LEADS.index(b)] + 1.0 / len(row))
    return frac


def coverage(sig, layout):
    exp = expected_fraction(layout)
    if exp is None or sig is None:
        return None
    got = np.isfinite(sig).mean(1)
    m = exp > 0
    return float(np.clip(got[m] / exp[m], 0, 1).mean())


def closure(ps):
    if not ps:
        return None, None
    try:
        cl = crosslead.analyse(ps).get("closure", {})
    except Exception:  # noqa: BLE001
        return None, None
    return cl.get("limb"), cl.get("goldberger")


def _unread_cov(entry):
    """A page not read has coverage 0, where the reference layout says what was printed."""
    return 0.0 if expected_fraction(entry.get("layout")) is not None else None


def _f(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


# ----------------------------------------------------------------------------- images
def render_signals(sig, title, w=1100, h=480):
    """The 12 signals as a 3x4 + II printout on a pink grid (25 mm/s, 10 mm/mV), NaN as gaps."""
    img = np.full((h, w, 3), 255, np.uint8)
    pxmm = (w - 40) / 250.0
    for i, x in enumerate(np.arange(20, w - 19, pxmm)):
        cv2.line(img, (int(round(x)), 0), (int(round(x)), h), (205, 205, 250) if i % 5 else (160, 160, 240), 1)
    for i, y in enumerate(np.arange(0, h, pxmm)):
        cv2.line(img, (0, int(round(y))), (w, int(round(y))), (205, 205, 250) if i % 5 else (160, 160, 240), 1)
    rows = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"], ["II"]]
    rh = h / 4.0
    for r, names in enumerate(rows):
        base = rh * (r + 0.6)
        for c, nm in enumerate(names):
            k = LEADS.index(nm)
            n = 5000 // len(names)
            lo = c * n
            y = sig[k, lo : lo + n] if sig is not None else np.full(n, np.nan)
            x0 = 20 + c * (250.0 / len(names)) * pxmm
            xs = x0 + np.arange(len(y)) / 500.0 * 25 * pxmm
            fin = np.isfinite(y)
            med = np.nanmedian(y) if fin.any() else 0.0
            ys = base - (y - med) * 10 * pxmm
            ys = np.clip(ys, r * rh + 2, (r + 1) * rh - 2)
            start = None
            for j in range(len(y) + 1):
                if j < len(y) and fin[j]:
                    start = j if start is None else start
                elif start is not None:
                    pts = np.stack([xs[start:j], ys[start:j]], 1).astype(np.int32)
                    if len(pts) > 1:
                        cv2.polylines(img, [pts], False, (40, 40, 40), 1, cv2.LINE_AA)
                    start = None
            cv2.putText(
                img, nm, (int(x0) + 4, int(r * rh + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 160), 1, cv2.LINE_AA
            )
    if sig is None:
        cv2.putText(img, title, (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 180), 2, cv2.LINE_AA)
    return img


def save_png8(img, path):
    """Line drawings: an 8-colour PNG is sharp and ~16 KB."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img[:, :, ::-1]).quantize(8).save(path, optimize=True)


def save_jpg(img, path, width=800, q=55):
    sc = min(1.0, width / img.shape[1])
    if sc < 1.0:
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q])


# ----------------------------------------------------------------------------- one method
def load_ecgdig(run_dir, ref, key, out_img):
    res = {r["id"]: r for r in json.loads((run_dir / "results.json").read_text())["results"]}
    items = {}
    for pid, entry in ref.items():
        r = res.get(pid)
        it = dict(read=bool(r and r.get("ok")))
        if it["read"]:
            sig_f = run_dir / "sig" / f"{pid}.npz"
            ps, sig = {}, None
            if sig_f.exists():
                z = np.load(sig_f)
                sig = z["signals"]
                for k in z.files:
                    if k.startswith("seg_"):
                        _, lead, idx = k.split("_")
                        ps.setdefault(lead, []).append((int(idx), z[k]))
                ps = {lead: [a for _, a in sorted(v)] for lead, v in ps.items()}
            limb, gold = closure(ps)
            src = run_dir / (r.get("image") or f"img/{pid}.jpg")
            if src.exists():
                save_jpg(cv2.imread(str(src)), out_img / key / f"{pid}.jpg")
                it["img"] = f"img/{key}/{pid}.jpg"
            chk = r.get("check", {})
            it.update(
                layout=r.get("layout"),
                rhythm=r.get("rhythm"),
                speed=r.get("speed"),
                duration=r.get("duration"),
                gains=r.get("gains"),
                checks={k: v for k, v in chk.items() if isinstance(v, bool)},
                cov=_f(coverage(sig, entry.get("layout"))),
                limb=_f(limb),
                gold=_f(gold),
                dup=_f(r.get("dup_II_nrmse")),
                sec=r.get("seconds"),
            )
        else:
            it.update(cov=_unread_cov(entry), checks={}, img=NOT_READ)
        items[pid] = it
    return items


def load_npz(d, ref, key, out_img, layout_map=None):
    items = {}
    for pid, entry in ref.items():
        f = d / f"{pid}.npz"
        sig = None
        lay = None
        if f.exists():
            z = np.load(f, allow_pickle=False)
            sig = np.asarray(z["signals"], float)
            # nothing read, or the notebook's fallback for a page it failed on: a flat (all-zero) series
            if not np.isfinite(sig).any() or np.nanstd(sig) < 1e-6:
                sig = None
            if "layout" in z.files:
                lay = str(z["layout"])
        it = dict(read=sig is not None, checks={})
        if sig is not None:
            ps = {nm: [sig[i]] for i, nm in enumerate(LEADS)}
            limb, gold = closure(ps)
            it.update(cov=_f(coverage(sig, entry.get("layout"))), limb=_f(limb), gold=_f(gold))
            if layout_map is not None:
                fam = layout_map.get(lay, lay)
                it["layout"] = fam
                if entry.get("layout"):
                    it["checks"]["layout"] = fam == entry["layout"]
        else:
            it.update(cov=_unread_cov(entry))
            if layout_map is not None and entry.get("layout"):
                it["checks"]["layout"] = False
        if sig is not None:
            save_png8(render_signals(sig, ""), out_img / key / f"{pid}.png")
            it["img"] = f"img/{key}/{pid}.png"
        else:
            it["img"] = NOT_READ
        items[pid] = it
    return items


def summarize(items, structure):
    vals = list(items.values())
    n = len(vals)

    def acc(k):
        xs = [v["checks"][k] for v in vals if k in v.get("checks", {})]
        return (round(sum(xs) / len(xs), 3), len(xs)) if xs else (None, 0)

    def med(k):
        xs = [v[k] for v in vals if v.get(k) is not None]
        return (round(float(np.median(xs)), 3), len(xs)) if xs else (None, 0)

    S = dict(n=n, read=sum(v["read"] for v in vals))
    for k in ("layout", "rhythm", "speed", "duration", "gain"):
        S[k] = acc(k)
    if structure == "all":
        ok = [
            all(v["checks"].get(k, True) for k in ("layout", "speed", "duration", "gain")) and v["read"] for v in vals
        ]
        S["allok"] = (round(sum(ok) / n, 3), n)
    else:
        S["allok"] = (None, 0)
    for k in ("cov", "limb", "gold", "dup"):
        S[k] = med(k)
    secs = [v["sec"] for v in vals if v.get("sec")]
    S["sec"] = (round(float(np.mean(secs)), 1), len(secs)) if secs else (None, 0)
    return S


# ----------------------------------------------------------------------------- page
CSS = """
:root{--bg:#f4f6f7;--surface:#fff;--fg:#17212b;--muted:#56636f;--line:#d3dade;--acc:#1f5fae;--ok:#0e8466;--ok-soft:#dcf2ea;--bad:#b8323a;--bad-soft:#fbe6e7;
--f-display:"Archivo","Helvetica Neue",Arial,sans-serif;--f-body:"IBM Plex Sans","Segoe UI",Roboto,Arial,sans-serif;--f-mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#11161b;--surface:#182028;--fg:#e4e9ee;--muted:#9aa7b3;--line:#2f3a45;--acc:#86aef0;--ok:#4fd1a8;--ok-soft:#16302a;--bad:#f08a90;--bad-soft:#3a1f22;color-scheme:dark}}
:root[data-theme=dark]{--bg:#11161b;--surface:#182028;--fg:#e4e9ee;--muted:#9aa7b3;--line:#2f3a45;--acc:#86aef0;--ok:#4fd1a8;--ok-soft:#16302a;--bad:#f08a90;--bad-soft:#3a1f22;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 var(--f-body)}
.wrap{max-width:1240px;margin:0 auto;padding:32px max(16px,env(safe-area-inset-left,0px)) 72px;display:grid;gap:22px}
h1{font-family:var(--f-display);font-size:clamp(1.7rem,4vw,2.5rem);font-weight:800;letter-spacing:-.02em;margin:0;line-height:1.15;text-wrap:balance}
.eyebrow{font-family:var(--f-mono);font-size:.76rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.lede{color:var(--muted);max-width:76ch;margin:.4rem 0 0}
.tabs{display:flex;flex-wrap:wrap;gap:6px}
.tabs button,.bar button{font:500 .88rem var(--f-body);border:1px solid var(--line);background:var(--surface);color:var(--fg);border-radius:99px;padding:6px 13px;cursor:pointer}
.tabs button[aria-pressed=true],.bar button[aria-pressed=true]{background:var(--fg);color:var(--bg);border-color:var(--fg)}
.tablewrap{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500;font-size:.78rem}
tr.sel td{background:color-mix(in srgb,var(--acc) 12%,transparent)}td.na{color:var(--muted)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.stat{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:11px 13px}
.stat b{display:block;font-family:var(--f-display);font-size:1.45rem;font-variant-numeric:tabular-nums}
.stat span{font-size:.8rem;color:var(--muted)}
.desc{color:var(--muted);font-size:.9rem;margin:0}
.legend{font-size:.85rem;color:var(--muted);max-width:92ch;display:grid;gap:4px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;position:sticky;top:0;background:var(--bg);padding:10px 0;z-index:5;border-bottom:1px solid var(--line)}
.bar .count{margin-left:auto;font-family:var(--f-mono);font-size:.82rem;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,370px),1fr));gap:16px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;overflow:hidden;min-width:0}
.card.fail{border-color:var(--bad)}
.pic{position:relative;background:#fff;aspect-ratio:1100/480}
.pic::after{content:attr(data-msg);position:absolute;inset:0;display:grid;place-items:center;color:#8a96a1;font:13px var(--f-mono)}
.pic.ok::after{content:none}.pic.err::after{color:var(--bad)}
.card img{position:relative;z-index:1;width:100%;height:100%;display:block;cursor:zoom-in;object-fit:contain}
.body{padding:11px 13px 13px;display:grid;gap:8px}
.top{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}.top .id{font-family:var(--f-mono);font-weight:500}
.dx{font-size:.8rem;color:var(--muted)}
.pill{font-family:var(--f-mono);font-size:.72rem;padding:1px 8px;border-radius:99px}
.pill.ok{background:var(--ok-soft);color:var(--ok)}.pill.bad{background:var(--bad-soft);color:var(--bad)}
.card table{font-size:.82rem}.card td,.card th{text-align:left;padding:3px 4px}
td.m{text-align:center;font-weight:700;width:22px}td.m.ok{color:var(--ok)}td.m.bad{color:var(--bad)}
.sig{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.8rem;color:var(--muted)}.sig b{color:var(--fg)}
.src{font-size:.78rem;color:var(--muted);overflow-wrap:anywhere}.src a{color:var(--acc)}
dialog{border:none;padding:0;max-width:min(96vw,1400px);background:transparent}dialog img{width:100%;border-radius:8px;background:#fff}
dialog::backdrop{background:rgba(0,0,0,.75)}
button:focus-visible,a:focus-visible,img:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
"""

JS = r"""
const L=DATA.lang, S=DATA.strings, M=DATA.methods, R=DATA.ref;
let cur=(M.find(m=>'#'+m.key===location.hash)||M[0]).key, filt='all';
const fmtP=v=>v==null?S.none:(100*v).toFixed(1).replace('.',L==='pt'?',':'.')+'%';
const fmtN=(v,d=3)=>v==null?S.none:v.toFixed(d).replace('.',L==='pt'?',':'.');
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function cell(pair,kind){const[v,n]=pair||[null,0];if(v==null)return `<td class="na">${S.na}</td>`;return `<td>${kind==='p'?fmtP(v):kind==='s'?fmtN(v,1):fmtN(v)}<small style="color:var(--muted)"> (${n})</small></td>`}
function table(){
  const h=`<tr><th>${S.method}</th><th>${S.read}</th><th>${S.layout}</th><th title="${S.allok}">${S.allok_s}</th><th>${S.coverage}</th><th>${S.limb}</th><th>${S.gold}</th><th>${S.dup}</th><th>${S.sec}</th></tr>`;
  const rows=M.map(m=>{const s=m.summary;return `<tr class="${m.key===cur?'sel':''}"><td>${esc(m.label)}</td><td>${s.read} ${S.of} ${s.n} (${fmtP(s.read/s.n)})</td>${cell(s.layout,'p')}${cell(s.allok,'p')}${cell(s.cov,'p')}${cell(s.limb)}${cell(s.gold)}${cell(s.dup)}${cell(s.sec,'s')}</tr>`}).join('');
  document.getElementById('cmp').innerHTML=`<table>${h}${rows}</table>`;
}
function stats(){
  const m=M.find(x=>x.key===cur), s=m.summary;
  const t=[[`${s.read} ${S.of} ${s.n}`,S.read],[fmtP(s.allok[0]),S.allok],[fmtP(s.layout[0]),S.layout],[fmtP(s.rhythm[0]),S.rhythm],[fmtP(s.speed[0]),S.speed],[fmtP(s.duration[0]),S.duration],[fmtP(s.gain[0]),S.gain],[fmtP(s.cov[0]),S.coverage],[fmtN(s.limb[0]),S.limb],[fmtN(s.gold[0]),S.gold],[fmtN(s.dup[0]),S.dup],[s.sec[0]==null?S.none:fmtN(s.sec[0],1)+' s',S.sec]];
  document.getElementById('stats').innerHTML=t.filter(x=>x[0]!==S.none&&x[0]!=='—').map(([b,l])=>`<div class="stat"><b>${b}</b><span>${l}</span></div>`).join('');
  document.getElementById('desc').textContent=m.desc;
}
function failed(it){return !it.read||Object.values(it.checks||{}).some(v=>v===false)}
function keep(it){
  if(filt==='all')return true; if(filt==='fail')return failed(it); if(filt==='notread')return !it.read;
  if(filt==='ein')return it.limb!=null&&it.limb>0.8; return it.checks&&it.checks[filt]===false;
}
function card(pid,it){
  const ref=R[pid], c=it.checks||{};
  const row=(lab,got,refv,k)=>`<tr><th>${lab}</th><td>${esc(got)}</td><td>${esc(refv)}</td><td class="m ${k in c?(c[k]?'ok':'bad'):''}">${k in c?(c[k]?'✓':'✗'):''}</td></tr>`;
  const st=it.layout!==undefined||it.speed!==undefined?`<table><tr><th></th><th>${S.got}</th><th>${S.ref}</th><th></th></tr>
   ${row(S.layout_s,it.layout??S.none,ref.layout??S.none,'layout')}
   ${it.speed!==undefined?row(S.rhythm_s,(it.rhythm||[]).join(' ')||'∅',(ref.rhythm||[]).join(' ')||'∅','rhythm')+row(S.speed,it.speed+' mm/s',ref.speed+' mm/s','speed')+row(S.duration,it.duration+' s',ref.duration+' s','duration')+row(S.gain,(it.gains||[]).join('/')+' mm/mV',(ref.gain||[]).join('/')+' mm/mV','gain'):''}</table>`:'';
  return `<article class="card ${failed(it)?'fail':''}"><div class="pic" data-msg="${S.loading}"><img src="${it.img}" alt="${esc(pid)}" decoding="async" data-z></div>
   <div class="body"><div class="top"><span class="id">${pid}</span><span class="pill ${failed(it)?'bad':'ok'}">${!it.read?S.notread:failed(it)?S.fail:'OK'}</span><span class="dx">${esc((ref.dx||[]).join(', '))}</span></div>
   ${st}<div class="sig"><span>${S.coverage.split(' (')[0]} <b>${fmtP(it.cov)}</b></span><span>Einthoven <b>${fmtN(it.limb)}</b></span><span>Goldberger <b>${fmtN(it.gold)}</b></span>${it.dup!=null?`<span>${S.dup.split(' (')[0]} <b>${fmtN(it.dup)}</b></span>`:''}${it.sec?`<span><b>${fmtN(it.sec,1)} s</b></span>`:''}</div>
   <div class="src"><a href="${esc(ref.url)}" target="_blank" rel="noopener">${S.open}</a></div></div></article>`;
}
function grid(){
  const m=M.find(x=>x.key===cur); const ids=Object.keys(m.items).sort(); const sel=ids.filter(p=>keep(m.items[p]));
  document.getElementById('grid').innerHTML=sel.map(p=>card(p,m.items[p])).join('');
  document.getElementById('count').textContent=`${sel.length} ${S.of} ${ids.length} ${S.pages}`;
}
function draw(){table();stats();grid();
  document.querySelectorAll('.tabs button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.m===cur));
  document.querySelectorAll('.bar button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.f===filt));}
document.querySelector('.tabs').innerHTML=M.map(m=>`<button type="button" data-m="${m.key}">${esc(m.label)}</button>`).join('');
document.querySelector('.tabs').addEventListener('click',e=>{const b=e.target.closest('button');if(b){cur=b.dataset.m;history.replaceState(null,'','#'+cur);draw()}});
document.querySelector('.bar').addEventListener('click',e=>{const b=e.target.closest('button');if(b&&b.dataset.f){filt=b.dataset.f;draw()}});
const dlg=document.getElementById('zoom');
document.getElementById('grid').addEventListener('click',e=>{const i=e.target.closest('img[data-z]');if(i){document.getElementById('zoomimg').src=i.src;dlg.showModal()}});
dlg.addEventListener('click',()=>dlg.close());
const G=document.getElementById('grid');
G.addEventListener('load',e=>{if(e.target.tagName==='IMG')e.target.parentNode.classList.add('ok')},true);
G.addEventListener('error',e=>{const i=e.target;if(i.tagName!=='IMG')return;
  if(!i.dataset.r){i.dataset.r=1;setTimeout(()=>{i.src=i.getAttribute('src')+'?r=1'},800)}
  else{i.parentNode.classList.add('err');i.parentNode.dataset.msg=S.loadfail}},true);
addEventListener('hashchange',()=>{const m=M.find(x=>'#'+x.key===location.hash);if(m){cur=m.key;draw()}});
draw();
"""


def write_page(path, lang, methods, ref, sources):
    S = T[lang]
    data = dict(
        lang=lang,
        strings=S,
        methods=[
            dict(
                key=m["key"], label=m["label"], desc=METHODS[m["key"]][1][lang], summary=m["summary"], items=m["items"]
            )
            for m in methods
        ],
        ref={
            pid: dict(
                layout=e.get("layout"),
                rhythm=e.get("rhythm"),
                speed=e.get("speed"),
                duration=e.get("duration"),
                gain=e.get("gain"),
                dx=e.get("diagnoses"),
                url=e.get("url"),
            )
            for pid, e in ref.items()
        },
    )
    filters = [
        ("all", S["all_"]),
        ("fail", S["fail"]),
        ("notread", S["notread"]),
        ("layout", S["layout"]),
        ("rhythm", S["rhythm"]),
        ("speed", S["speed"]),
        ("gain", S["gain"]),
        ("duration", S["duration"]),
        ("ein", S["ein"]),
    ]
    srcs = "".join(f"<li>{html.escape(METHODS[k][0])}: {html.escape(v)}</li>" for k, v in sources.items())
    doc = f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{html.escape(S["title"])}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{CSS}</style></head><body><div class="wrap">
<header><div class="eyebrow">LITFL · {len(ref)} {S["pages"]} · {date.today().isoformat()}</div><h1>{html.escape(S["title"])}</h1>
<p class="lede">{html.escape(S["lede"])}</p></header>
<div class="tablewrap" id="cmp"></div>
<div class="tabs" role="toolbar" aria-label="{html.escape(S["method"])}"></div>
<p class="desc" id="desc"></p>
<div class="stats" id="stats"></div>
<div class="legend"><div>{S["legend_closure"]}</div><div>{S["legend_cov"]}</div><div>{S["src_note"]}:<ul style="margin:2px 0 0 18px;padding:0">{srcs}</ul></div></div>
<div class="bar" role="toolbar">{"".join(f'<button type="button" data-f="{k}">{html.escape(v)}</button>' for k, v in filters)}<span class="count" id="count"></span></div>
<div class="grid" id="grid"></div></div>
<dialog id="zoom"><img id="zoomimg" alt=""></dialog>
<script>const DATA={json.dumps(data, ensure_ascii=False, separators=(",", ":"))};{JS}</script></body></html>"""
    path.write_text(doc, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=HERE / "reference.json")
    ap.add_argument("--method", action="append", default=[], help="KEY:KIND:PATH[:SOURCE] (KIND ecgdig or npz)")
    a = ap.parse_args()
    ref = {k: v for k, v in json.loads(a.reference.read_text())["images"].items() if v.get("review") != "unavailable"}
    out_img = a.out / "img"
    methods, sources = [], {}
    for spec in a.method:
        key, kind, path, *src = spec.split(":", 3)
        path = Path(path)
        if kind == "ecgdig":
            items = load_ecgdig(path, ref, key, out_img)
        else:
            items = load_npz(path, ref, key, out_img, OED_LAYOUTS if key == "oed" else None)
        structure = "all" if kind == "ecgdig" else ("layout" if key == "oed" else "none")
        methods.append(dict(key=key, label=METHODS[key][0], items=items, summary=summarize(items, structure)))
        if src:
            sources[key] = src[0]
        print(key, json.dumps(methods[-1]["summary"]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    save_png8(render_signals(None, "not read"), a.out / NOT_READ)
    write_page(a.out / "index.html", "en", methods, ref, sources)
    write_page(a.out / "index.pt.html", "pt", methods, ref, sources)
    (a.out / "summary.json").write_text(json.dumps({m["key"]: m["summary"] for m in methods}, indent=1) + "\n")
    print("written", a.out)


if __name__ == "__main__":
    main()
