"""Figures of the solution write-ups (solution-writeup/figures/*.png).

    python solution-writeup/make_figures.py                 # every figure
    python solution-writeup/make_figures.py c2 h2           # some of them

Everything is drawn from (1) a synthetic page with exact ground truth rendered by ecgdig.synth
(no benchmark image is published here), (2) ecgdig itself run on that page, and (3) the numbers in
solution-writeup/results.json (taken from docs/experiments-log.md). The hybrid figures that run a
network need its ONNX: ECGDIG_ROW_MODEL (row network, with its .json sidecar) and ECGDIG_PAGE_MODEL;
without them those figures are skipped.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from ecgdig import LEADS, Config, digitize  # noqa: E402
from ecgdig.synth import render, synth_signals  # noqa: E402

OUT = HERE / "figures"
RES = json.loads((HERE / "results.json").read_text())

# ---------------------------------------------------------------- style
C = dict(
    us="#0072B2",
    us2="#56B4E9",
    cl="#009E73",
    net="#D55E00",
    warn="#E69F00",
    pm="#7F7F7F",
    truth="#111111",
    bad="#C0392B",
    grid="#DDDDDD",
    geo="#4C78A8",
    struct="#F58518",
    sig="#54A24B",
    out="#B279A2",
    light="#F2F2F2",
    ink="#222222",
    quiet="#666666",
)
plt.rcParams.update(
    {
        "font.family": ["Source Sans Pro", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 170,
    }
)
try:  # the font used for the figures of the blog post, if present
    import glob as _g

    from matplotlib import font_manager as fm

    for f in _g.glob("/usr/local/lib/python3*/site-packages/font_source_sans_pro/files/*.ttf"):
        fm.fontManager.addfont(f)
except Exception:  # noqa: BLE001
    pass


def save(fig, name, dpi=None):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.06, facecolor="white", dpi=dpi)
    plt.close(fig)
    print("written", OUT / f"{name}.png")


def letter(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right")


def rgb(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB) if a.ndim == 3 else a


def box(ax, x, y, w, h, title, body="", color=C["geo"], fs=8.5, alpha=0.13):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=color, ec=color, lw=1.1, alpha=alpha
        )
    )
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc="none", ec=color, lw=1.1)
    )
    ax.text(
        x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=fs + 0.5, fontweight="bold", color=C["ink"]
    )
    if body:
        ax.text(
            x + w / 2, y + h - 0.045, body, ha="center", va="top", fontsize=fs - 1, color=C["ink"], linespacing=1.25
        )


def arrow(ax, x0, y0, x1, y1, color=C["quiet"], lw=1.2, style="-|>"):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0)
    )


# ---------------------------------------------------------------- the example page
_EX = {}


def example(kind="photo"):
    """A synthetic 3x4+1 page with exact ground truth; `photo`: rotation, perspective, shadow, JPEG."""
    if kind in _EX:
        return _EX[kind]
    rng = np.random.default_rng(7)
    sig = synth_signals(rng)
    img, shown, meta = render(sig, rng, degrade="medium" if kind == "photo" else "none")
    r = digitize(img, Config(), return_debug=True)
    _EX[kind] = (sig, img, shown, meta, r)
    return _EX[kind]


def snr(g, p):
    m = np.isfinite(g) & np.isfinite(p)
    if m.sum() < 10:
        return float("nan")
    g, p = g[m] - np.mean(g[m]), p[m] - np.mean(p[m])
    return 10 * np.log10(np.sum(g**2) / max(np.sum((g - p) ** 2), 1e-12))


# ================================================================ classical
def _thumbs():
    """Small views of the example page at each stage (for the flowchart)."""
    from ecgdig.geometry import grid_map, paper_mask

    sig, img, shown, meta, r = example()
    rect, D, B, it = r["rectified"], r["ink"], r["bin"], r["internals"]
    H, W = rect.shape[:2]
    y1 = it["rows"][1]
    band = slice(max(0, int(y1 - 0.09 * H)), int(y1 + 0.09 * H))
    xs = slice(int(0.05 * W), int(0.45 * W))
    pm = paper_mask(img)
    inp = rgb(img).copy()
    cnt, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(inp, cnt, -1, (0, 114, 178), 8)
    G = grid_map(img, pm)
    h_, w_ = G.shape
    c_ = G[h_ // 2 - 128 : h_ // 2 + 128, w_ // 2 - 128 : w_ // 2 + 128]
    F = np.log1p(np.fft.fftshift(np.abs(np.fft.fft2(c_ - c_.mean()))))
    lat = rgb(rect)[band, xs].copy()
    for k in range(0, lat.shape[1], 50):
        lat[:, k : k + 2] = (0, 114, 178)
    bb = cv2.cvtColor(255 - B.astype(np.uint8) * 255, cv2.COLOR_GRAY2RGB)
    for y in it["rows"]:
        cv2.line(bb, (0, int(y)), (W, int(y)), (0, 158, 115), 6)
    pulses = rgb(rect)[band, : int(0.12 * W)]
    x0 = bb.copy()
    cv2.line(x0, (int(it["x0"]), 0), (int(it["x0"]), H), (213, 94, 0), 8)
    dbg = rgb(r["debug_image"])
    t = np.arange(5000) / 500
    fig_ = plt.figure(figsize=(3, 1.2), dpi=120)
    a_ = fig_.add_axes([0, 0, 1, 1])
    I, II, III = (np.asarray(r["per_segment"][l][0], float) for l in ("I", "II", "III"))
    a_.plot(t[:1250], (I - II + III)[:1250], color="k", lw=0.8)
    a_.plot(t[:1250], (r["signals"][0] - r["signals"][1] + r["signals"][2])[:1250], color=C["net"], lw=0.8)
    a_.axis("off")
    fig_.canvas.draw()
    fus = np.asarray(fig_.canvas.buffer_rgba())[..., :3]
    plt.close(fig_)
    fig_ = plt.figure(figsize=(3, 1.2), dpi=120)
    a_ = fig_.add_axes([0, 0, 1, 1])
    q = r.get("quality") or {}
    vals = [
        ((q.get("leads") or {}).get(l) or {}).get("score", np.nan)
        if isinstance((q.get("leads") or {}).get(l), dict)
        else np.nan
        for l in LEADS
    ]
    a_.bar(range(12), np.nan_to_num(vals, nan=0.5), color=C["out"])
    a_.axis("off")
    fig_.canvas.draw()
    qual = np.asarray(fig_.canvas.buffer_rgba())[..., :3]
    plt.close(fig_)
    return {
        0: inp,
        1: F,
        2: rgb(rect)[band, xs],
        3: lat,
        4: D[band, xs],
        5: (B[band, xs] > 0).astype(np.uint8),
        6: bb[::4, ::4],
        7: dbg[::4, ::4],
        8: pulses,
        9: x0[::4, ::4],
        10: dbg[band, xs],
        11: dbg[band, int(0.2 * W) : int(0.32 * W)],
        12: fus,
        13: qual,
    }


def c1():
    """Pipeline flowchart of the classical reader."""
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [
        # (title, body, color)
        ("1  Paper", "scan test, GrabCut,\nsheet crop", C["geo"]),
        ("2  Scale & skew", "grid period by block\nautocorrelation, 1 vs 5 mm", C["geo"]),
        ("3  Rectification", "local Fourier phase of the\ngrid -> unwrap -> RANSAC H", C["geo"]),
        ("4  Non-flat paper", "phase residual -> cubic +\n5 mm cells; line snapping", C["geo"]),
        ("5  Grid removal", "transmittance model\nink x grid template", C["struct"]),
        ("6  Binarization", "Otsu on thin structures,\nhysteresis, local contrast", C["struct"]),
        ("7  Columns & rows", "blank gaps, baseline tracks,\ncoverage peaks, pulses", C["struct"]),
        ("8  Layout", "hypotheses scored by OCR,\nboundaries, closure, duplicates", C["struct"]),
        ("9  Speed & gain", "'25 mm/s' OCR + QRS width;\n1 mV pulse per row", C["sig"]),
        ("10  Time origin", "row edges vote x0;\nbeat registration", C["sig"]),
        ("11  Tracking", "Viterbi over the ink runs\nof each column", C["sig"]),
        ("12  Centre line", "elliptical-pen inversion,\nanalysis by synthesis", C["sig"]),
        ("13  Fusion", "duplicates + projection on\nI-II+III=0, aVR+aVL+aVF=0", C["out"]),
        ("14  Quality", "per-lead score without\nground truth", C["out"]),
    ]
    w, h = 0.165, 0.25
    xs = [0.02 + i * 0.195 for i in range(5)]
    ys = [0.66, 0.35, 0.04]
    order = []
    for r_, y in enumerate(ys):
        cols = xs if r_ % 2 == 0 else xs[::-1]
        for x in cols:
            order.append((x, y))
    order = order[: len(stages)]
    thumbs = _thumbs()
    for k, ((x, y), (t, b, c)) in enumerate(zip(order, stages)):
        box(ax, x, y, w, h, t, b, color=c)
        th = thumbs.get(k)
        if th is not None:
            ia = ax.inset_axes([x + 0.012, y + 0.008, w - 0.024, h * 0.52], transform=ax.transData)
            ia.imshow(th, cmap="gray_r" if th.ndim == 2 else None, aspect="auto", interpolation="antialiased")
            ia.set_xticks([])
            ia.set_yticks([])
            for sp in ia.spines.values():
                sp.set_color(c)
                sp.set_linewidth(0.6)
    for (x0, y0), (x1, y1) in zip(order[:-1], order[1:]):
        if y0 == y1:
            if x1 > x0:
                arrow(ax, x0 + w + 0.004, y0 + h / 2, x1 - 0.004, y1 + h / 2)
            else:
                arrow(ax, x0 - 0.004, y0 + h / 2, x1 + w + 0.004, y1 + h / 2)
        else:
            arrow(ax, x0 + w / 2, y0 - 0.004, x1 + w / 2, y1 + h + 0.004)
    # input and output
    ax.text(0.02, 0.965, "photo / scan / PDF raster  ->", fontsize=10, color=C["quiet"], va="center")
    x_, y_ = order[-1]
    arrow(ax, x_ + w + 0.004, y_ + h / 2, x_ + w + 0.06, y_ + h / 2, color=C["ink"], lw=1.6)
    ax.text(
        x_ + w + 0.065,
        y_ + h / 2,
        "12 leads x 5,000\nsamples (mV, 500 Hz)\n+ layout, speed, gain,\nquality",
        fontsize=9,
        va="center",
        color=C["ink"],
    )
    for c, lab, xx in (
        (C["geo"], "geometry", 0.42),
        (C["struct"], "page structure", 0.52),
        (C["sig"], "signal", 0.66),
        (C["out"], "consistency", 0.75),
    ):
        ax.add_patch(Rectangle((xx, 0.955), 0.014, 0.02, color=c, alpha=0.6))
        ax.text(xx + 0.02, 0.965, lab, fontsize=9, va="center")
    ax.text(
        0.98,
        -0.01,
        "no trained model: every stage is computer vision, dynamic programming or physiology",
        ha="right",
        fontsize=8.5,
        color=C["quiet"],
        style="italic",
    )
    save(fig, "c1_pipeline")


def c2():
    """Walk-through of one page through the stages."""
    from ecgdig.geometry import paper_mask

    sig, img, shown, meta, r = example()
    rect, D, B, it = r["rectified"], r["ink"], r["bin"], r["internals"]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    a = axs[0, 0]
    a.imshow(rgb(img))
    a.set_title("a  input: synthetic phone photo (rotation, perspective, shadow, JPEG)", loc="left")
    pm = paper_mask(img)
    ov = rgb(img).copy()
    cnt, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnt, -1, (0, 114, 178), 6)
    a = axs[0, 1]
    a.imshow(ov)
    a.set_title("b  paper found (contour); grid period -> px/mm and skew", loc="left")
    a = axs[0, 2]
    a.imshow(rgb(rect))
    a.set_title(f"c  rectified to {r['ppmm'] and 10} px/mm by the grid phase", loc="left")
    a = axs[1, 0]
    a.imshow(D, cmap="gray_r", vmin=0, vmax=1)
    a.set_title("d  ink map: grid removed (transmittance model)", loc="left")
    bb = cv2.cvtColor((255 - B.astype(np.uint8) * 255), cv2.COLOR_GRAY2RGB)
    for y in it["rows"]:
        cv2.line(bb, (0, int(y)), (bb.shape[1], int(y)), (0, 158, 115), 3)
    cv2.line(bb, (int(it["x0"]), 0), (int(it["x0"]), bb.shape[0]), (213, 94, 0), 3)
    for p in it["pulses"]:
        if p:
            cv2.rectangle(
                bb,
                (int(p["x_start"]) - 6, int(p["top"]) - 6),
                (int(p["x_end"]) + 6, int(p["foot"]) + 6),
                (230, 159, 0),
                4,
            )
    a = axs[1, 1]
    a.imshow(bb)
    a.set_title("e  binary map; rows (green), 1 mV pulses (orange), time origin x0", loc="left")
    a = axs[1, 2]
    a.imshow(rgb(r["debug_image"]))
    a.set_title(f"f  traced centre lines; layout {r['layout']} read", loc="left")
    for a in axs.ravel():
        a.axis("off")
    plt.tight_layout()
    save(fig, "c2_walkthrough", dpi=110)


def c3():
    """Rectification: the grid as a 2D periodic signal."""
    from ecgdig.geometry import grid_map, paper_mask

    sig, img, shown, meta, r = example()
    pm = paper_mask(img)
    G = grid_map(img, pm)
    H, W = G.shape
    cy, cx, s = H // 2, W // 2, 160
    crop = G[cy - s : cy + s, cx - s : cx + s]
    F = np.fft.fftshift(np.abs(np.fft.fft2(crop - crop.mean())))
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    axs[0].imshow(rgb(img)[cy - s : cy + s, cx - s : cx + s])
    axs[0].set_title("a  input crop (tilted, perspective)", loc="left")
    axs[1].imshow(crop, cmap="magma")
    axs[1].set_title("b  grid map (grid colour, ink clamped)", loc="left")
    axs[2].imshow(np.log1p(F), cmap="viridis")
    axs[2].set_title("c  local spectrum: 1 mm and 5 mm peaks", loc="left")
    rect = r["rectified"]
    Hr, Wr = rect.shape[:2]
    rc = rgb(rect)[Hr // 2 - 220 : Hr // 2 + 220, Wr // 2 - 300 : Wr // 2 + 300].copy()
    for k in range(0, rc.shape[1], 50):
        rc[:, k : k + 2] = (0, 114, 178)
    for k in range(0, rc.shape[0], 50):
        rc[k : k + 2, :] = (0, 114, 178)
    axs[3].imshow(rc)
    axs[3].set_title("d  rectified: the 5 mm lines fall on a regular lattice (blue)", loc="left")
    for a in axs:
        a.axis("off")
    fig.text(
        0.5,
        -0.04,
        "The phase of the grid's Fourier peaks in overlapping tiles gives each tile's position on the lattice; "
        "quality-guided 2D unwrapping turns the phases into correspondences, RANSAC fits the homography, and the "
        "residual phase gives a smooth (cubic) and a local (5 mm cell) correction for curved or creased paper.",
        ha="center",
        fontsize=8.5,
        color=C["quiet"],
        wrap=True,
    )
    save(fig, "c3_rectification", dpi=120)


def c4():
    """Tracking: ink runs per column, the Viterbi path and the centre line."""
    sig, img, shown, meta, r = example()
    B, D = r["bin"], r["ink"]
    j = [j for j in r["jobs"] if j.get("lead") == "V2"][0]
    xg, yg = np.asarray(j["xg"], float), np.asarray(j["yg"], float)
    top, bot = np.asarray(j["top"], float), np.asarray(j["bot"], float)
    xt = j["xa"] + np.arange(len(top))
    k = int(np.nanargmin(yg))  # the tallest R wave of the segment
    xa, xb = int(xg[k] - 55), int(xg[k] + 140)
    yy = yg[(xg >= xa) & (xg < xb)]
    ya, yb = int(np.nanmin(yy) - 20), int(np.nanmax(yy) + 25)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    ext = (xa, xb, yb, ya)
    axs[0].imshow(D[ya:yb, xa:xb], cmap="gray_r", vmin=0, vmax=1, extent=ext, aspect="auto")
    axs[0].set_title("a  ink map around one beat of V2", loc="left")
    axs[1].imshow(B[ya:yb, xa:xb], cmap="Greys", extent=ext, aspect="auto", alpha=0.35)
    for x in range(xa, xb, 2):
        col = B[ya:yb, x]
        rr = np.flatnonzero(np.diff(np.r_[0, col.astype(np.int8), 0]))
        for s0, s1 in zip(rr[::2], rr[1::2]):
            axs[1].plot([x, x], [ya + s0, ya + s1 - 1], color=C["warn"], lw=1.3, solid_capstyle="butt")
    m = (xg >= xa) & (xg < xb)
    axs[1].plot(xg[m], yg[m], color=C["us"], lw=1.8, label="Viterbi path")
    axs[1].set_title("b  ink runs of each column (orange) and the path chosen", loc="left")
    axs[1].legend(loc="lower right")
    axs[2].imshow(D[ya:yb, xa:xb], cmap="gray_r", vmin=0, vmax=1, extent=ext, aspect="auto", alpha=0.5)
    mt = (xt >= xa) & (xt < xb)
    axs[2].plot(xt[mt], top[mt], color=C["cl"], lw=1.1, label="top edge of the pen")
    axs[2].plot(xt[mt], bot[mt], color=C["net"], lw=1.1, label="bottom edge")
    axs[2].plot(xg[m], yg[m], color=C["us"], lw=1.6, label="centre line")
    axs[2].set_title("c  pen edges -> centre line (elliptical-pen inversion)", loc="left")
    axs[2].legend(loc="lower right")
    for a_ in axs:
        a_.set_xticks([])
        a_.set_yticks([])
        a_.set_xlim(xa, xb)
        a_.set_ylim(yb, ya)
    fig.text(
        0.5,
        -0.05,
        "Viterbi costs: continuity in y, a saturated prior towards the row's baseline, a penalty for flat stretches "
        "on another lead's baseline, rigid translation of steep strokes, bridges over weak ink, and a failure state.",
        ha="center",
        fontsize=8.5,
        color=C["quiet"],
    )
    plt.tight_layout()
    save(fig, "c4_tracking")


def c5():
    """Layout as hypothesis and verification."""
    lay = ["3x4+1", "6x2", "12x1", "3x4"]
    scores = {}
    for L in lay:
        rng = np.random.default_rng(11)
        s_ = synth_signals(rng)
        img, _, _ = render(s_, rng, degrade="light", layout=L)
        rr = digitize(img, Config())
        scores[L] = (
            rr["layout"],
            (rr.get("layout_info") or {}).get("ranking", [])[:5],
            (rr.get("layout_info") or {}).get("parts", {}),
        )
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
    for a, L in zip(axs, lay):
        got, rk, parts = scores[L]
        names = [n for _, n in rk][::-1]
        vals = [v for v, _ in rk][::-1]
        cols = [C["us"] if n == got else C["pm"] for n in names]
        a.barh(names, vals, color=cols)
        a.axvline(0, color="k", lw=0.6)
        a.set_title(f"printed {L} -> read {got}", loc="left")
        a.set_xlabel("hypothesis score")
    fig.text(
        0.5,
        -0.08,
        "Each layout of the library (3x4, 3x4+1/2/3, 6x2, 12x1, 6- and 3-strip pages, Cabrera order, split gain) is "
        "fitted to the rows and columns found; the score adds the OCR of lead names, boundary marks, Einthoven/Goldberger "
        "closure of the leads it implies, agreement of duplicated leads and a prior. Confidence = margin to the runner-up.",
        ha="center",
        fontsize=8.5,
        color=C["quiet"],
        wrap=True,
    )
    plt.tight_layout()
    save(fig, "c5_layout")


def c6():
    """Fusion: the limb leads before and after the projection on Einthoven's law."""
    sig, img, shown, meta, r = example()
    ps = r["per_segment"]
    t = np.arange(5000) / 500
    I, II, III = (np.asarray(ps[l][0], float) for l in ("I", "II", "III"))
    e0 = I - II + III
    m = np.isfinite(e0)
    lo, hi = (np.flatnonzero(m)[[0, -1]] / 500) if m.any() else (0, 2.5)
    fig, axs = plt.subplots(2, 1, figsize=(13, 5.8), sharex=True)
    for l, x, c in (("I", I, C["us"]), ("II", II, C["net"]), ("III", III, C["cl"])):
        axs[0].plot(t, x, color=c, lw=0.9, label=l)
    axs[0].plot(t, e0, color="k", lw=1.2, label="I - II + III (should be 0)")
    axs[0].set_title(
        "a  limb leads as read, before fusion: the closure residual (black) exposes the reading errors", loc="left"
    )
    axs[0].legend(ncol=4, loc="upper right")
    axs[0].set_ylabel("mV")
    i = LEADS.index("III")
    g = np.where(shown[i], sig[i], np.nan)[:5000]
    S = r["signals"][i][:5000]
    axs[1].plot(t, g, color=C["truth"], lw=1.8, label="ground truth")
    axs[1].plot(t, III, color=C["cl"], lw=1, label=f"III as read ({snr(g, III):.1f} dB)")
    axs[1].plot(t, S, color=C["net"], lw=1, label=f"III after the projection ({snr(g, S):.1f} dB)")
    axs[1].set_title(
        "b  the least-squares projection on I - II + III = 0 and aVR + aVL + aVF = 0 (occluded samples absorb the correction)",
        loc="left",
    )
    axs[1].set_ylabel("mV")
    axs[1].set_xlabel("s")
    axs[1].legend(loc="upper right")
    axs[1].set_xlim(lo - 0.05, hi + 0.05)
    plt.tight_layout()
    save(fig, "c6_fusion")


def c7():
    """Digitized vs ground truth on the example page."""
    sig, img, shown, meta, r = example()
    P = r["signals"]
    t = np.arange(sig.shape[1]) / 500
    fig, axs = plt.subplots(4, 1, figsize=(13, 8), sharex=False)
    for a, (l, t0, t1) in zip(axs, (("II", 0, 10), ("aVL", 2.5, 5), ("V2", 5, 7.5), ("V6", 7.5, 10))):
        i = LEADS.index(l)
        m = shown[i] & (t >= t0) & (t <= t1)
        g = np.where(m, sig[i], np.nan)
        p = np.where(m, P[i][: sig.shape[1]], np.nan)
        a.plot(t, g, color=C["truth"], lw=1.6, label="ground truth")
        a.plot(t, p, color=C["net"], lw=1.0, label="ecgdig classical")
        a.set_xlim(t0, t1)
        a.set_ylabel("mV")
        a.set_title(f"{l}   SNR {snr(g, p):.1f} dB", loc="left")
    axs[0].legend(loc="upper right", ncol=2)
    axs[-1].set_xlabel("s")
    plt.tight_layout()
    save(fig, "c7_signals")


def c8():
    """Generality: the probe pages, ours vs the Kaggle winners and Open-ECG-Digitizer."""
    v = RES["probe_variants"]
    P = RES["probe"]
    meth = list(P)
    M = np.array([P[k] for k in meth])
    fig, ax = plt.subplots(figsize=(14, 3.9))
    im = ax.imshow(M, cmap="RdYlGn", vmin=-5, vmax=28, aspect="auto")
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels([f"{k}\n{RES['probe_labels'][k]}" for k in v], fontsize=7, rotation=0)
    ax.set_yticks(range(len(meth)))
    ax.set_yticklabels(meth)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(
                j,
                i,
                f"{M[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="k" if -1 < M[i, j] < 24 else "white",
            )
    ax.axvline(6.5, color="k", lw=1.2)
    ax.text(3, -0.85, "our drawing (K)", ha="center", fontsize=9)
    ax.text(10.5, -0.85, "ecg-image-kit, the Kaggle generator (E)", ha="center", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("segment SNR (dB)")
    ax.set_title(
        "20 PTB-XL records (fold 10) per variant, one change per variant; a page not read counts 0 dB",
        loc="left",
        pad=22,
    )
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "c8_probe_pages")


# ================================================================ hybrid
def _h1_thumbs():
    """Network outputs on the example page, for the architecture figure (None without the models)."""
    sig, img, shown, meta, r = example()
    rect = r["rectified"]
    H, W = rect.shape[:2]
    th = {}
    from ecgdig.photonorm import tone_map as _pn

    try:
        dark = (img.astype(np.float32) * 0.3 + 15).astype(np.uint8)
        out_ = _pn(dark)
        out_ = out_[0] if isinstance(out_, tuple) else out_
        th["photo"] = np.hstack([rgb(dark)[::4, ::4], rgb(out_)[::4, ::4]])
    except Exception:  # noqa: BLE001
        th["photo"] = None
    from ecgdig.restore import classical as _rest

    y1 = r["internals"]["rows"][1]
    crop = rect[int(y1 - 120) : int(y1 + 120), int(0.3 * W) : int(0.45 * W)]
    bl = cv2.GaussianBlur(crop, (0, 0), 4)
    try:
        rs, _ = _rest(cv2.resize(bl, None, fx=1, fy=1))
        rs = cv2.resize(rs, (bl.shape[1], bl.shape[0]))
    except Exception:  # noqa: BLE001
        rs = bl
    th["restore"] = np.hstack([rgb(bl), rgb(rs)])
    pmod = os.environ.get("ECGDIG_PAGE_MODEL", "")
    if pmod and Path(pmod).exists():
        from ecgdig.pagemodel import predict as _pp

        base, bnd, cls = _pp(rect, 10.0, pmod)
        cm = cls[1:].argmax(0) + 1
        cm[cls[0] > 0.5] = 0
        lut = (plt.get_cmap("tab20")(np.linspace(0, 1, 13))[:, :3] * 255).astype(np.uint8)
        lut[0] = 255
        th["page"] = np.hstack([cv2.cvtColor((255 - base * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB), lut[cm]])
    rm = os.environ.get("ECGDIG_ROW_MODEL", "")
    if rm and Path(rm).exists():
        from ecgdig.inkmodel import predict_row

        xup = (
            int(json.loads(Path(rm).with_suffix(".json").read_text()).get("xup", 1))
            if Path(rm).with_suffix(".json").exists()
            else 1
        )
        y0, P = predict_row(rect, y1, rm, xup=xup)
        th["row"] = (255 - np.clip(P[150:360, int(0.3 * W) * xup : int(0.45 * W) * xup] * 255, 0, 255)).astype(np.uint8)
    return th


def h1():
    """Where the networks plug into the classical skeleton."""
    th = _h1_thumbs()
    fig, ax = plt.subplots(figsize=(15, 8.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ys, w, h = 0.40, 0.118, 0.13
    cl = [
        ("Paper & geometry", "rectification by\nthe grid phase"),
        ("Ink & binarization", "grid removed"),
        ("Columns, rows, pulses", "gaps, tracks, peaks"),
        ("Layout", "hypothesis +\nverification"),
        ("Speed, gain, x0", "OCR, pulses,\nrow edges"),
        ("Trace per row", "network height\n(classical fallback)"),
        ("Fusion", "Einthoven,\nduplicates"),
    ]
    xs = [0.015 + i * 0.141 for i in range(len(cl))]
    for (t, b_), x in zip(cl, xs):
        box(ax, x, ys, w, h, t, b_, color=C["out"] if t == "Fusion" else C["cl"], fs=8.2)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, x0 + w + 0.003, ys + h / 2, x1 - 0.003, ys + h / 2)
    nets = [  # (title, body, thumb key, x of the box, index of the stage it feeds)
        (
            "Photometric normalisation",
            "tone map when the page spans\n< 100 grey levels; faint-pen stretch",
            "photo",
            0.0,
            0,
        ),
        ("Restoration (candidate)", "Wiener deconvolution of blurred\npages; both readings kept", "restore", 0.2, 1),
        ("Page network", "baselines, lead changes, lead\nnames + pulses (13 classes)", "page", 0.4, 3),
        ("Row network", "signal height per column of\neach row strip, 20 px/mm", "row", 0.80, 5),
        ("Row-start network (candidate)", "sub-pixel start of each row", None, 0.615, 4),
    ]
    for t, b_, k, x, tgt in nets:
        bw = 0.18 if k else 0.16
        box(ax, x + 0.005, 0.66, bw, 0.32, t, b_, color=C["net"], fs=8.2)
        im = th.get(k) if k else None
        if im is not None:
            ia = ax.inset_axes([x + 0.015, 0.675, bw - 0.02, 0.17], transform=ax.transData)
            ia.imshow(im, cmap="gray" if im.ndim == 2 else None, aspect="auto")
            ia.set_xticks([])
            ia.set_yticks([])
        arrow(ax, x + 0.005 + bw / 2, 0.657, xs[tgt] + w / 2, ys + h + 0.004, color=C["net"])
    if tgt == 4:
        pass
    ax.text(0.6, 0.67 - 0.012, "", fontsize=7)
    # selections
    box(ax, 0.2, 0.04, 0.6, 0.25, "Two readings, keep the better one", "", color=C["warn"])
    for i, (a_, b2) in enumerate(
        (
            ("classical structure", "page-network structure"),
            ("original page", "restored page"),
            ("upright", "turned 90/180 degrees"),
        )
    ):
        yy = 0.205 - i * 0.055
        ax.text(
            0.24,
            yy,
            a_,
            fontsize=8.5,
            ha="left",
            va="center",
            bbox=dict(fc="white", ec=C["cl"], boxstyle="round,pad=0.25"),
        )
        ax.text(0.43, yy, "vs", fontsize=8.5, ha="center", va="center", color=C["quiet"])
        ax.text(
            0.47,
            yy,
            b2,
            fontsize=8.5,
            ha="left",
            va="center",
            bbox=dict(fc="white", ec=C["net"], boxstyle="round,pad=0.25"),
        )
    ax.text(
        0.765,
        0.15,
        "read both in full,\nscore each reading\n(internal quality +\nlimb closure),\nkeep the higher",
        fontsize=8.5,
        ha="right",
        va="center",
        color=C["ink"],
    )
    arrow(ax, 0.5, 0.293, 0.5, ys - 0.004, color=C["warn"])
    ax.text(
        0.0,
        1.005,
        "Classical skeleton (green) keeps the structure; the networks (orange) inform or replace single stages. "
        "Every network is trained on generated pages (PTB-XL signals), never on PM-ECG-ID or LITFL.",
        fontsize=9.5,
        color=C["ink"],
    )
    save(fig, "h1_architecture")


def _row_example():
    rm = os.environ.get("ECGDIG_ROW_MODEL", "")
    if not rm or not Path(rm).exists():
        return None
    sig, img, shown, meta, _ = example()
    r = digitize(img, Config(row_model=rm, row_mode="replace"), return_debug=True)
    return sig, img, shown, meta, r, rm


def h2():
    """The row network: input strip, probability map, decoded trace."""
    ex = _row_example()
    if ex is None:
        print("h2 skipped: set ECGDIG_ROW_MODEL")
        return
    sig, img, shown, meta, r, rm = ex
    import json as _j

    from ecgdig.inkmodel import predict_row

    xup = (
        int(_j.loads(Path(rm).with_suffix(".json").read_text()).get("xup", 1))
        if Path(rm).with_suffix(".json").exists()
        else 1
    )
    rect = r["rectified"]
    y = r["internals"]["rows"][1]
    y0, P = predict_row(rect, y, rm, xup=xup)
    W = rect.shape[1]
    xa, xb = int(0.30 * W), int(0.48 * W)
    strip = rect[max(0, y0) : y0 + P.shape[0], xa:xb]
    Pc = P[:, xa * xup : xb * xup]
    fig, axs = plt.subplots(3, 1, figsize=(13, 9.4), gridspec_kw=dict(height_ratios=[1, 1, 0.9]))
    axs[0].imshow(rgb(strip), aspect="auto")
    axs[0].set_title("a  row strip (512 px tall) around row 2 of the rectified page", loc="left")
    axs[1].imshow(Pc, cmap="magma", aspect="auto")
    axs[1].set_title(
        f"b  network output: probability of the signal height per column ({xup * 10} px/mm across)", loc="left"
    )
    for a in axs[:2]:
        a.axis("off")
    rc = digitize(img, Config(), return_debug=False)["signals"]
    t = np.arange(sig.shape[1]) / 500
    l = "aVL"
    i = LEADS.index(l)
    m = shown[i]
    g = np.where(m, sig[i], np.nan)
    axs[2].plot(t, g, color=C["truth"], lw=1.8, label="ground truth")
    axs[2].plot(
        t,
        np.where(m, rc[i][: len(t)], np.nan),
        color=C["cl"],
        lw=1,
        label=f"classical centre line ({snr(g, rc[i][: len(t)]):.1f} dB)",
    )
    axs[2].plot(
        t,
        np.where(m, r["signals"][i][: len(t)], np.nan),
        color=C["net"],
        lw=1,
        label=f"row network ({snr(g, r['signals'][i][: len(t)]):.1f} dB)",
    )
    mm = np.flatnonzero(m)
    axs[2].set_xlim(mm[0] / 500, mm[-1] / 500)
    axs[2].legend(loc="upper right")
    axs[2].set_ylabel("mV")
    axs[2].set_xlabel("s")
    axs[2].set_title(f"c  {l}: decoded by the sub-pixel centroid within ±3 px of each column's peak", loc="left")
    plt.tight_layout()
    save(fig, "h2_row_network")


def h3():
    """Training data of the row network (schematic + real generated examples)."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.9))
    items = []
    for deg in ("none", "heavy"):
        rng = np.random.default_rng(3)
        s_ = synth_signals(rng)
        img, _, _ = render(s_, rng, degrade=deg)
        H, W = img.shape[:2]
        items.append(img[int(0.32 * H) : int(0.48 * H), int(0.25 * W) : int(0.6 * W)])
    eik = (
        sorted(Path("/home/claude/work/e0/test").glob("E0_*.png")) if Path("/home/claude/work/e0/test").exists() else []
    )
    if eik:
        e = cv2.imread(str(eik[0]))
        H, W = e.shape[:2]
        items.append(e[int(0.45 * H) : int(0.6 * H), int(0.25 * W) : int(0.6 * W)])
    titles = [
        "a  synthetic strip (PTB-XL bank + our renderer), 40%",
        "b  rendered photo degradations (blur, 1/32 resolution, JPEG, shadows)",
        "c  ecg-image-kit page with exact labels (matplotlib pixel convention), 25%",
    ]
    for a, im, ttl in zip(axs, items, titles):
        a.imshow(rgb(im))
        a.set_title(ttl, loc="left", fontsize=8.6)
        a.axis("off")
    fig.text(
        0.5,
        -0.06,
        "Plus 35% real strips from the Kaggle training images (holdout records excluded; labels fitted with the "
        "known signal). Never PM-ECG-ID or LITFL. Labels: <= 2 px per column, the signal height split between the two "
        "pixels it falls between; BCE with a high positive weight.",
        ha="center",
        fontsize=8.5,
        color=C["quiet"],
    )
    save(fig, "h3_training_data")


def h4():
    """Progress over the two weeks of the hybrid."""
    pr = RES["progress"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    x = np.arange(len(pr))
    pm = [p.get("pm60", np.nan) for p in pr]
    kg = [p.get("kaggle_whole", np.nan) for p in pr]
    a = axs[0]
    a.plot(x, pm, "o-", color=C["us"], label="PM-ECG-ID, 60-scenario mean (dB)")
    kx = [i for i, v in enumerate(kg) if np.isfinite(v)]
    a.plot(kx, [kg[i] for i in kx], "s-", color=C["net"], label="Kaggle training images, official metric (dB)")
    a.axhline(14.48, color=C["pm"], ls="--", lw=1)
    a.text(len(pr) - 1, 14.6, "PMcardio 14.48", ha="right", color=C["pm"], fontsize=8.5)
    for i, _p in enumerate(pr):
        a.text(
            i,
            pm[i] - 0.75,
            str(i + 1),
            ha="center",
            fontsize=8,
            color="white",
            bbox=dict(boxstyle="circle,pad=0.2", fc=C["us"], ec="none"),
        )
    a.text(
        0.0,
        0.99,
        "\n".join(f"{i + 1}  {p['what']}" for i, p in enumerate(pr)),
        transform=a.transAxes,
        va="top",
        fontsize=7.8,
        color=C["ink"],
    )
    a.set_xticks(x)
    a.set_xticklabels([p["date"] for p in pr])
    a.set_ylabel("dB")
    a.legend(loc="lower right")
    a.set_title("a  whole-database results of each adopted default", loc="left")
    a.set_ylim(6.5, 25)
    ht = RES["hidden_test"]
    b = axs[1]
    xx = np.arange(len(ht))
    b.bar(xx - 0.18, [h["public"] for h in ht], 0.36, color=C["us2"], label="public")
    b.bar(xx + 0.18, [h["private"] for h in ht], 0.36, color=C["us"], label="private")
    for i, h in enumerate(ht):
        b.text(i + 0.18, h["private"] + 0.1, f"{h['private']:.2f}", ha="center", fontsize=8)
    b.set_xticks(xx)
    b.set_xticklabels([h["what"] for h in ht], fontsize=8)
    b.set_ylim(12, 14.2)
    b.legend()
    b.set_title("b  Kaggle hidden test (late submissions, CPU, 9 h)", loc="left")
    b.set_ylabel("dB")
    plt.tight_layout()
    save(fig, "h4_progress")


def h5():
    """What each step was worth (paired runs)."""
    ab = RES["ablation"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    lab = [f"{a['step']}  [{a['bench']}]" for a in ab][::-1]
    val = [a["gain"] for a in ab][::-1]
    col = [C["warn"] if "candidate" in a["step"] else C["us"] for a in ab][::-1]
    ax.barh(lab, val, color=col)
    for i, v in enumerate(val):
        ax.text(v + 0.02, i, f"+{v:.2f}", va="center", fontsize=8.5)
    ax.set_xlabel("dB gained in a paired run (same images before and after)")
    ax.set_title("Adopted steps (blue) and current candidates (orange)", loc="left")
    save(fig, "h5_ablation")


def h6():
    """Other open digitizers on the same pages."""
    pd = RES["pm_dev"]
    pf = RES["pm_dev_failed"]
    lt = RES["litfl"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
    a = axs[0]
    k = list(pd)
    a.barh(k[::-1], [pd[x] for x in k][::-1], color=[C["pm"] if "Open" in x else C["us"] for x in k][::-1])
    for i, x in enumerate(k[::-1]):
        a.text(pd[x] + 0.1, i, f"{pd[x]:.2f} dB  ({pf[x]:.1f}% leads failed)", va="center", fontsize=8.3)
    a.set_xlim(0, 15.5)
    a.set_xlabel("PMcardio-style SNR (dB), 300 ECGs = 5 per scenario")
    a.set_title("a  PM-ECG-ID development set", loc="left")
    b = axs[1]
    xx = np.arange(len(lt["methods"]))
    b.bar(xx - 0.18, lt["limb"], 0.36, color=C["us"], label="I - II + III")
    b.bar(xx + 0.18, lt["goldberger"], 0.36, color=C["us2"], label="aVR + aVL + aVF")
    b.set_xticks(xx)
    b.set_xticklabels([f"{m}\n({p} pages read)" for m, p in zip(lt["methods"], lt["pages"])], fontsize=8)
    b.set_ylabel("closure residual / signal RMS (median)")
    b.legend()
    b.set_title("b  LITFL (102 real pages, no signal truth): lower = more self-consistent", loc="left")
    plt.tight_layout()
    save(fig, "h6_other_methods")


def h7():
    """Where the gap to PMcardio is."""
    g = RES["pm_groups"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(3)
    ax.bar(x - 0.18, g["ecgdig"], 0.36, color=C["us"], label="ecgdig (current default)")
    ax.bar(x + 0.18, g["PMcardio"], 0.36, color=C["pm"], label="PMcardio (its paper's groups)")
    for i in range(3):
        d = g["ecgdig"][i] - g["PMcardio"][i]
        ax.text(
            i,
            max(g["ecgdig"][i], g["PMcardio"][i]) + 0.4,
            f"{d:+.2f}",
            ha="center",
            fontsize=9,
            color=C["bad"] if d < 0 else C["cl"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(g["labels"])
    ax.set_ylabel("PMcardio-style SNR (dB)")
    ax.legend(loc="upper left")
    ax.set_title("PM-ECG-ID scenarios grouped as in PMcardio's paper (whole run, 61% of the ECGs)", loc="left")
    save(fig, "h7_gap_to_pmcardio")


FIGS = dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5, c6=c6, c7=c7, c8=c8, h1=h1, h2=h2, h3=h3, h4=h4, h5=h5, h6=h6, h7=h7)

if __name__ == "__main__":
    for k in sys.argv[1:] or list(FIGS):
        FIGS[k]()
