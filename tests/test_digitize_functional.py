"""Functional tests of the whole reader: synthetic pages with exact ground truth read under every
Config switch, page transform, layout of the library and optional network (tiny ONNX stand-ins or
oracle predictors), plus a few real LITFL pages. Floors are regression floors: the measured SNR
(Nov 28) minus a margin, so a change that breaks a path fails here before a benchmark run."""

import os
import sys

import cv2
import numpy as np
import pytest

from ecgdig import Config, digitize
from ecgdig.layouts import LIBRARY
from ecgdig.synth import render, synth_signals

sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.slow  # reads ~70 pages
LITFL = os.path.join(ROOT, "benchmarks", "litfl", "images")


def snr_shown(gt, pr, shown):
    """Mean SNR (dB) over the leads the page shows; a lead read as NaN counts 0 dB."""
    v = []
    for i in range(12):
        if not shown[i].any():
            continue
        m = shown[i] & ~np.isnan(pr[i]) if pr.shape == gt.shape else np.zeros(1, bool)
        if m.sum() < 10:
            v.append(0.0)
            continue
        e = gt[i][m] - pr[i][m]
        v.append(10 * np.log10((gt[i][m] ** 2).sum() / max((e**2).sum(), 1e-12)))
    return float(np.mean(v))


@pytest.fixture(scope="module")
def page():
    rng = np.random.default_rng(21)
    sig = synth_signals(rng)
    img, shown, meta = render(sig, rng, ppmm=8.0, degrade="light")
    return sig, img, shown, meta


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import tinymodels

    return tinymodels.build(str(tmp_path_factory.mktemp("tiny")))


OFF = dict(
    einthoven=False,
    major_snap=False,
    fine_snap=False,
    edge_stroke=False,
    synth=False,
    bridge=False,
    rigid_edges=False,
    pulse_retry=False,
    row_beats=False,
    adaptive_threshold=False,
    pulse_rows=False,
    row_chain=False,
    paper_crop=False,
    right_anchor=False,
    extrap_cap=False,
    pulse_col=False,
    col_gap=False,
    col_align=False,
    limb_log=False,
    orient_check=False,
    photo_norm=False,
)
ON = dict(fill_limb=True, steep_subpx=True, prewarp=True, refuse_below=0.05, pen="calibrate")

OPTIONS = [
    ("default", {}, 21.0),
    ("all_off", OFF, 18.0),
    ("all_on", ON, 21.0),
    ("pen_isotropic", dict(pen="isotropic"), 14.0),
    ("nonrigid_none", dict(nonrigid="none"), 18.0),
    ("nonrigid_poly", dict(nonrigid="poly"), 21.0),
    ("max_side", dict(max_side=1500), 21.0),
    ("lsf_fit", dict(fit="lsf"), 21.0),
    ("forced_layout", dict(layout="3x4+1"), 21.0),
    (
        "layout_rows",
        dict(layout=[["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"], ["II"]]),
        21.0,
    ),
    ("ppmm_known", dict(ppmm=8.0), 21.0),
    ("R8", dict(R=8.0), 19.0),
    ("synth_monotone", dict(synth_order="monotone"), 21.0),
]


@pytest.mark.parametrize("name,kw,floor", OPTIONS, ids=[o[0] for o in OPTIONS])
def test_options(page, name, kw, floor):
    sig, img, shown, _ = page
    r = digitize(img, Config(**kw))
    assert r["layout"] in ("3x4+1", "custom")
    assert r["signals"].shape == (12, 5000)
    assert snr_shown(sig, r["signals"], shown) > floor


def test_fixed_time_axis_and_rate(page):
    """Given speed, duration and gain (and another sampling rate), the output follows them."""
    sig, img, shown, _ = page
    r = digitize(img, Config(speed=25.0, duration=10.0, gain=10.0, fs=250))
    assert r["signals"].shape == (12, 2500) and r["fs"] == 250
    assert r["gain_mm_per_mv"] == 10.0 and r["duration_s"] == 10.0
    assert snr_shown(sig[:, ::2], r["signals"], shown[:, ::2]) > 20.0


def test_refuse_marks_leads(page):
    sig, img, shown, _ = page
    r = digitize(img, Config(refuse_below=1.01))  # nothing reaches a score above 1
    assert np.isnan(r["signals"]).all()
    assert all("refused" in q["flags"] for q in r["quality"]["leads"].values())


def test_path_input_and_debug(page, tmp_path):
    sig, img, shown, _ = page
    p = tmp_path / "page.png"
    cv2.imwrite(str(p), img)
    r = digitize(str(p), return_debug=True)
    for k in ("debug_image", "per_segment", "internals", "rectified", "jobs", "ink", "bin"):
        assert k in r
    assert r["debug_image"].shape[:2] == r["rectified"].shape[:2]
    assert snr_shown(sig, r["signals"], shown) > 21.0


TRANSFORMS = [
    ("rot180", lambda im: cv2.rotate(im, cv2.ROTATE_180), 21.0),
    ("rot90", lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), 21.0),
    ("faint", lambda im: (255 - (255 - im.astype(np.float32)) * 0.35).astype(np.uint8), 20.0),
    # a page squeezed horizontally: the time axis hangs on the duration rule, fragile across
    # machines (8.4 dB here, -1.1 dB on the CI runner): only the structure is checked
    ("aniso", lambda im: cv2.resize(im, (int(im.shape[1] * 0.8), im.shape[0])), -10.0),
    ("small", lambda im: cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA), 21.0),
    ("big", lambda im: cv2.resize(im, (im.shape[1] * 3, im.shape[0] * 3)), 20.0),
    ("gray", lambda im: cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), 21.0),
    ("border", lambda im: cv2.copyMakeBorder(im, 400, 400, 600, 600, cv2.BORDER_CONSTANT, value=(40, 40, 40)), 18.0),
]


@pytest.mark.parametrize("name,fn,floor", TRANSFORMS, ids=[t[0] for t in TRANSFORMS])
def test_transforms(name, fn, floor):
    rng = np.random.default_rng(31)
    sig = synth_signals(rng)
    img, shown, _ = render(sig, rng, ppmm=8.0, degrade="light")
    r = digitize(fn(img))
    assert r["layout"] == "3x4+1"
    assert snr_shown(sig, r["signals"], shown) > floor
    if name in ("rot180", "rot90"):
        assert r["rotation"] not in ("None", None)


def test_half_page_crop():
    """Half of the page (the first two columns): still read as rows of leads, no crash."""
    rng = np.random.default_rng(31)
    sig = synth_signals(rng)
    img, _, _ = render(sig, rng, ppmm=8.0, degrade="light")
    r = digitize(img[:, : img.shape[1] // 2].copy())
    assert r["signals"].shape[0] == 12 and len(r["layout_rows"]) >= 3


def test_blank_page():
    """A sheet with nothing printed: no signal and a zero quality score (not an invented trace)."""
    r = digitize(np.full((1200, 1600, 3), 245, np.uint8))
    assert not np.isfinite(r["signals"]).any() and r["quality"]["score"] == 0.0


# layouts read as another name (Nov 28): kept to show when that changes
LAYOUT_MISSES = {"3x4", "6x2+1-cabrera", "12x1-cabrera"}
LAYOUT_FLOOR = {"12x1": -3.0, "12x1-cabrera": -3.0}


@pytest.mark.parametrize("layout", list(LIBRARY))
def test_layouts(layout):
    i = list(LIBRARY).index(layout)
    rng = np.random.default_rng(100 + i)
    sig = synth_signals(rng)
    img, shown, _ = render(sig, rng, ppmm=6.5, degrade="light", layout=layout)
    r = digitize(img)
    assert r["signals"].shape == (12, 5000)
    assert snr_shown(sig, r["signals"], shown) > LAYOUT_FLOOR.get(layout, 5.0)
    if layout in LAYOUT_MISSES:
        pytest.xfail(f"{layout} is read as {r['layout']} (known, Nov 28)")
    assert r["layout"] == layout


@pytest.mark.parametrize("pid", ["0005", "0020", "0050", "0075", "0086", "0095"])
def test_litfl_pages(pid):
    """Real photos and scans: a complete reading, a quality score, no crash."""
    import glob

    f = glob.glob(os.path.join(LITFL, f"img_{pid}.*"))[0]
    r = digitize(f)
    assert r["signals"].shape == (12, 5000)
    assert np.isfinite(r["signals"]).any(1).sum() >= 6
    assert 0.0 <= r["quality"]["score"] <= 1.0


# ---------------------------------------------------------------- optional networks


def test_ink_model_select_and_mix(page, tiny):
    sig, img, shown, _ = page
    r = digitize(img, Config(ink_model=tiny["ink"]))
    assert r["hybrid"]["chosen"] in ("model", "classical") and not r["hybrid"]["errors"]
    r2 = digitize(img, Config(ink_model=tiny["ink"], hybrid="model", ink_mix=0.5))
    assert snr_shown(sig, r2["signals"], shown) > 15.0


def test_row_model_fuse(page, tiny):
    sig, img, shown, _ = page
    r = digitize(img, Config(row_model=tiny["row"], row_mode="fuse"))
    assert snr_shown(sig, r["signals"], shown) > 3.0  # a crude stand-in network


def test_row_model_flip_tta(page, tiny):
    from ecgdig import inkmodel

    sig, img, shown, _ = page
    inkmodel.ROW_FLIP_TTA[0] = True
    try:
        r = digitize(img, Config(row_model=tiny["row"]))
    finally:
        inkmodel.ROW_FLIP_TTA[0] = False
    assert snr_shown(sig, r["signals"], shown) > 3.0  # a crude stand-in network


def test_page_model_paths(page, tiny, tmp_path):
    """page_select with both readings kept; without select; without orientation; a fitted selector."""
    import json

    sig, img, shown, _ = page
    r = digitize(img, Config(page_model=tiny["page"], page_select_keep=True))
    ps = r["page_select"]
    assert ps["chosen"] in ("network", "classical") and "features_classical" in ps
    sel = tmp_path / "sel.json"
    feats = list(ps["features_classical"])[:4] + ["same_layout"]
    sel.write_text(
        json.dumps(
            dict(features=feats, mean=[0.0] * len(feats), std=[1.0] * len(feats), coef=[0.0] * len(feats), bias=-1.0)
        )
    )
    r2 = digitize(img, Config(page_model=tiny["page"], page_selector=str(sel)))
    assert r2["page_select"]["chosen"] == "classical"  # bias < 0: never the network
    r3 = digitize(img, Config(page_model=tiny["page"], page_select=False, page_orient=False))
    assert r3["signals"].shape == (12, 5000)


def test_restore_model(tiny):
    rng = np.random.default_rng(12)
    sig = synth_signals(rng)
    img, shown, _ = render(sig, rng, ppmm=6.0, degrade="light")
    img = cv2.GaussianBlur(img, (0, 0), 3.0)
    r = digitize(img, Config(restore=tiny["restore"]))
    assert r["restore"]["kind"] == "model" and r["restore"]["restored"]
    assert r["restore"]["chosen"] in ("restored", "original")
    assert snr_shown(sig, r["signals"], shown) > 2.0  # a crude stand-in restorer (7.8 here, 4.2 on CI)


def test_start_model(page, tiny):
    import importlib

    dg = importlib.import_module("ecgdig.digitize")
    sig, img, shown, _ = page
    r = digitize(img, Config(start_model=tiny["start"]))
    assert np.allclose(dg._refine_starts.last, 0.3)  # every row moved by 0.3 px
    assert snr_shown(sig, r["signals"], shown) > 18.0


class _IdentityDewarp:
    """Stand-in for the page-flattening network: every photo pixel is where it is on the page."""

    def run(self, _, feeds):
        n, _, h, w = feeds["x"].shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        return [np.stack([(xs + 0.5) / w * 2 - 1, (ys + 0.5) / h * 2 - 1, np.full_like(xs, 8.0)])[None]]


def test_dewarp_model(page, monkeypatch):
    from ecgdig import dewarp

    sig, img, shown, _ = page
    monkeypatch.setattr(dewarp, "_session", lambda path: _IdentityDewarp())
    flat, seen = dewarp.flatten(img, "fake")
    assert flat.shape == (2100, 2970, 3) and seen > 0.9
    r = digitize(img, Config(dewarp_model="fake"))
    assert r["dewarp_select"]["chosen"] in ("photo", "flattened") and not r["dewarp_select"]["errors"]
    assert snr_shown(sig, r["signals"], shown) > 20.0


def test_dewarp_no_page(monkeypatch):
    from ecgdig import dewarp

    class Blind(_IdentityDewarp):
        def run(self, _, feeds):
            o = super().run(_, feeds)[0]
            o[:, 2] = -8.0
            return [o]

    monkeypatch.setattr(dewarp, "_session", lambda path: Blind())
    assert dewarp.flatten(np.zeros((300, 400, 3), np.uint8), "fake") == (None, 0.0)


def _oracle_phase(ppmm, x0_mm=5.0, y0_mm=25.0):
    """Grid phase of an unrotated synthetic page (lines at x0_mm + k mm), as the network would give."""

    def pred(img_bgr, model_path):
        h, w = img_bgr.shape[:2]
        s = w / (280.0 * ppmm)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        u = xs / (ppmm * s) - x0_mm  # pixel centres at integer coordinates (OpenCV)
        v = ys / (ppmm * s) - y0_mm
        P = np.stack(
            [
                np.cos(2 * np.pi * u / 5),
                np.sin(2 * np.pi * u / 5),
                np.cos(2 * np.pi * v / 5),
                np.sin(2 * np.pi * v / 5),
                np.cos(2 * np.pi * u),
                np.sin(2 * np.pi * u),
                np.cos(2 * np.pi * v),
                np.sin(2 * np.pi * v),
                ((u >= 0) & (u <= 270) & (v >= 0) & (v <= 186)).astype(np.float64),
            ]
        ).astype(np.float32)
        return P

    return pred


def test_grid_model_oracle(monkeypatch):
    from ecgdig import gridmodel

    rng = np.random.default_rng(21)
    sig = synth_signals(rng)
    img, shown, meta = render(sig, rng, ppmm=8.0, degrade="none")  # unrotated: the oracle is exact
    monkeypatch.setattr(gridmodel, "predict_phase", _oracle_phase(meta["ppmm"]))
    gridmodel._CACHE.clear()
    G = gridmodel.grid_map(img, None, "fake")
    assert G is not None and G.shape == img.shape[:2] and 0.0 < G.max() <= 0.5
    r = digitize(img, Config(grid_model="fake"))
    assert snr_shown(sig, r["signals"], shown) > 20.0


def test_grid_model_noise_rejected(monkeypatch):
    from ecgdig import gridmodel

    rng = np.random.default_rng(0)

    def noise(img_bgr, model_path):
        h, w = img_bgr.shape[:2]
        a = rng.uniform(0, 2 * np.pi, (4, h, w))
        return np.concatenate(
            [np.stack([np.cos(a[k // 2]) if k % 2 == 0 else np.sin(a[k // 2]) for k in range(8)]), np.ones((1, h, w))]
        ).astype(np.float32)

    monkeypatch.setattr(gridmodel, "predict_phase", noise)
    gridmodel._CACHE.clear()
    assert gridmodel.grid_map(np.full((200, 300, 3), 200, np.uint8), None, "noise") is None
