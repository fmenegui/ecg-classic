"""Smaller ecgdig modules: command line (in process), synthetic set + evaluation, redraw, the
analysis-by-synthesis helpers, restoration gates, the ONNX predictors' plumbing (tiny models),
the page-network decoder on hand-built maps, quality helpers and ablation flags."""

import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import tinymodels

    return tinymodels.build(str(tmp_path_factory.mktemp("tiny")))


@pytest.fixture(scope="module")
def page_png(tmp_path_factory):
    from ecgdig.synth import render, synth_signals

    rng = np.random.default_rng(5)
    img, _, _ = render(synth_signals(rng), rng, ppmm=6.0, degrade="none")
    p = tmp_path_factory.mktemp("cli") / "page.png"
    cv2.imwrite(str(p), img)
    return p


def test_cli_main_in_process(page_png, tmp_path, capsys):
    from ecgdig.__main__ import main

    out = tmp_path / "o"
    main(
        [
            str(page_png),
            "-o",
            str(out),
            "--layout",
            "3x4+1",
            "--speed",
            "25",
            "--gain",
            "10",
            "--duration",
            "10",
            "--fs",
            "250",
            "--ppmm",
            "6",
            "--fill-limb",
            "--no-einthoven",
        ]
    )
    assert "ok:" in capsys.readouterr().out
    meta = json.loads((tmp_path / "o.json").read_text())
    assert meta["layout"] == "3x4+1" and meta["fs"] == 250
    sig = np.loadtxt(tmp_path / "o.csv", delimiter=",", skiprows=1)
    assert sig.shape == (2500, 13)
    main([str(page_png)])  # default prefix: next to the image
    assert page_png.with_suffix(".csv").exists()


def test_flags_env_at_import():
    env = dict(os.environ, ECGDIG_FLAGS="inkmodel.ROW_FLIP_TTA=True; ")
    r = subprocess.run(
        [sys.executable, "-c", "import ecgdig, ecgdig.inkmodel as m; print(m.ROW_FLIP_TTA[0])"],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert r.stdout.strip() == "True"


def test_dataset_and_evaluate(tmp_path, capsys):
    from ecgdig.evaluate import evaluate, snr_db
    from ecgdig.synth import make_dataset

    make_dataset(str(tmp_path), n=2, seed=4, degrade="none", layout="mix")
    files = sorted(os.listdir(tmp_path))
    assert files == ["ecg_000.json", "ecg_000.npz", "ecg_000.png", "ecg_001.json", "ecg_001.npz", "ecg_001.png"]
    A = evaluate(str(tmp_path))
    assert A.shape == (2, 13) and np.nanmean(A[:, :12]) > 5
    assert "OVERALL MEAN" in capsys.readouterr().out
    assert np.isnan(snr_db(np.ones(5), np.ones(5)))
    # a page that cannot be read is reported, not raised
    cv2.imwrite(str(tmp_path / "ecg_001.png"), np.zeros((4, 4, 3), np.uint8))
    A2 = evaluate(str(tmp_path), verbose=False)
    assert A2.shape == (2, 13)


def test_plot_ecg(tmp_path):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from ecgdig.layouts import LEADS
    from ecgdig.plot import plot_ecg

    sig = np.sin(np.linspace(0, 60, 5000))[None].repeat(12, 0).astype(np.float32)
    for lay, rh in (("3x4+1", None), ("6x2", "II"), ([["I", "-aVR"], ["V1"]], None), ("nope", None)):
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_ecg(ax, sig, LEADS, layout=lay, rhythm=rh, title="t")
        fig.savefig(tmp_path / "p.png")
        plt.close(fig)
    assert (tmp_path / "p.png").stat().st_size > 1000


def test_synthesis_helpers():
    from ecgdig import synthesis as S

    v, lab = S._pav(np.array([1.0, 3.0, 2.0, 4.0, 0.0]))
    assert np.all(np.diff(v) >= 0) and len(lab) == 5
    x, y = S.monotone_order(np.array([0, 1, 2, 1.5, 3, 4.0]), np.arange(6.0))
    assert np.all(np.diff(x) > 0)
    x2, y2 = S._densify(np.array([0.0, 0.5]), np.array([0.0, 0.0]), 1.0)
    assert len(x2) == 2
    D = np.zeros((40, 200), np.float32)
    assert S.estimate_psf(D, np.arange(5.0), np.full(5, 20.0), 1.0) is None
    xs = np.arange(10.0)
    assert S.synth_refine(D, xs, xs, 1.0)[0].shape == (10,)  # too short: unchanged
    xl = np.arange(100.0)
    out = S.synth_refine(D, xl, np.full(100, 20.0), 3.0)  # thick pen: unchanged
    np.testing.assert_array_equal(out[0], xl)
    # a blurred horizontal line: the fit stays on it
    yy = np.arange(40)[:, None]
    D2 = (1 - np.exp(-2.0 * np.exp(-0.5 * ((yy - 20.3) / 1.1) ** 2))) * np.ones((1, 200))
    xf, yf = S.synth_refine(D2.astype(np.float32), xl + 50, np.full(100, 21.0), 1.0, order="monotone")
    assert abs(np.median(yf) - 20.3) < 0.5


def test_restore_gates():
    from ecgdig.restore import blur_sigma, classical, restore

    assert blur_sigma(np.full((50, 50), 128, np.uint8)) == 0.0
    small = np.full((300, 400, 3), 230, np.uint8)
    cv2.line(small, (10, 150), (390, 160), (20, 20, 20), 2)
    out, info = classical(small)
    assert info["upscale"] > 1 and max(out.shape[:2]) >= 2000
    gray = small.mean(2).astype(np.uint8)
    out2, info2 = classical(cv2.GaussianBlur(gray, (0, 0), 4))
    assert out2.ndim == 2 and info2["upscale"] > 1
    o3, i3 = restore(small, "classical")
    assert i3["kind"] == "classical"


def test_restore_model_paths(tiny):
    from ecgdig import restoremodel

    sharp = np.full((1800, 2400, 3), 230, np.uint8)
    cv2.line(sharp, (0, 900), (2399, 905), (0, 0, 0), 3)
    out, info = restoremodel.run(sharp, tiny["restore"])
    assert out is sharp and not info["restored"]
    g = cv2.GaussianBlur(sharp[:600, :800].mean(2).astype(np.uint8), (0, 0), 3)
    out, info = restoremodel.run(g, tiny["restore"])  # grey and small: upscaled and restored
    assert info["restored"] and out.ndim == 3 and max(out.shape[:2]) == restoremodel.LONG


def test_gridmodel_predict_phase(tiny):
    from ecgdig import gridmodel

    img = np.full((600, 900, 3), 200, np.uint8)
    P = gridmodel.predict_phase(img, tiny["grid"])
    assert P.shape == (9, 600, 900) and 0 < P[8].mean() < 0.1
    gridmodel._CACHE.clear()
    assert gridmodel.grid_map(img, None, tiny["grid"]) is None  # confidence too low
    G = gridmodel.grid_map_from_phase(
        np.concatenate([np.ones((8, 20, 30)), np.ones((1, 20, 30))]), paper=np.zeros((20, 30), np.uint8)
    )
    assert G.max() == 0
    for k in range(8):  # cache bound
        gridmodel._CACHE[("k", k)] = None
    assert gridmodel.grid_map(np.full((64, 64, 3), 1, np.uint8), None, tiny["grid"]) is None


def test_dewarp_predict_field(tiny):
    from ecgdig import dewarp

    f, vis = dewarp.predict_field(np.full((300, 400, 3), 128, np.uint8), tiny["dewarp"])
    assert f.shape == (2, 512, 704) and vis.max() < 0.01
    assert dewarp.flatten(np.full((300, 400, 3), 128, np.uint8), tiny["dewarp"]) == (None, 0.0)


def test_inkmodel_predict_and_decode(tiny):
    from ecgdig import inkmodel

    img = np.full((700, 900, 3), 230, np.uint8)
    cv2.line(img, (0, 300), (899, 320), (0, 0, 0), 2)
    P = inkmodel.predict(img, tiny["ink"])
    assert P.shape == (700, 900) and P[310, 450] > 0.9 and P[100, 450] < 0.1
    y0, Pr = inkmodel.predict_row(img, 310, tiny["row"], h=256, xup=1)
    assert Pr.shape == (256, 900) and y0 == 182
    y0, Pr = inkmodel.predict_row(img, 20, tiny["row"], h=256, xup=4)  # strip above the page: padded, tiled
    assert Pr.shape == (256, 3600) and y0 < 0
    y, conf = inkmodel.decode_columns(np.eye(8, 5), y0=10)
    np.testing.assert_allclose(y, 10 + np.arange(5), atol=1e-6)


def _maps(rows_y, W=400, H=200, x0=20, x1=380, change=None):
    base = np.zeros((H, W), np.float32)
    for y in rows_y:
        base[y - 1 : y + 2, x0:x1] = 0.9
    bnd = np.zeros_like(base)
    if change is not None:
        bnd[:, change - 1 : change + 2] = 0.9
    cls = np.zeros((13, H, W), np.float32)
    cls[0] = 0.2
    cls[1] = 0.8
    return base, bnd, cls


def test_pagemodel_decode_and_filters():
    from ecgdig import pagemodel as pm

    rows = pm.decode(*_maps([40, 80, 120, 160], change=200))
    assert np.allclose([r["y"] for r in rows], [40, 80, 120, 160], atol=1.0)
    assert all(r["x0"] <= 21 and r["x1"] >= 378 for r in rows)
    assert pm.decode(*_maps([])) == []
    short = [dict(y=10, x0=0, x1=100), dict(y=20, x0=0, x1=10)]
    assert pm.length_filter(short) == short[:1] and pm.length_filter([]) == []
    edge = [dict(y=y) for y in (10, 100, 110, 120, 130)]
    assert [r["y"] for r in pm.edge_filter(edge)] == [100, 110, 120, 130]
    edge2 = [dict(y=y) for y in (100, 110, 120, 130, 300)]
    assert [r["y"] for r in pm.edge_filter(edge2)] == [100, 110, 120, 130]


def test_pagemodel_on_page(tiny):
    from ecgdig import pagemodel as pm
    from ecgdig.synth import render, synth_signals

    rng = np.random.default_rng(2)
    img, _, _ = render(synth_signals(rng), rng, ppmm=10.0, degrade="none")
    base, bnd, cls = pm.predict(img, 10.0, tiny["page"])
    assert base.shape == bnd.shape == cls.shape[1:] and np.allclose(cls.sum(0), 1, atol=1e-4)
    assert pm.orientation_score(img, 10.0, tiny["page"]) >= 0.0
    blank = np.full((400, 600, 3), 255, np.uint8)
    assert pm.orientation_score(blank, 10.0, tiny["page"]) == 0.0


def test_quality_assess():
    from ecgdig import quality
    from ecgdig.layouts import LEADS
    from ecgdig.synth import synth_signals

    sig = synth_signals(np.random.default_rng(0))
    q = quality.assess(sig, LEADS, 500)
    assert 0 <= q["score"] <= 1 and set(q["leads"]) == set(LEADS)
    flat = np.zeros_like(sig)
    qf = quality.assess(flat, LEADS, 500)
    assert qf["score"] <= q["score"]
    nan = np.full_like(sig, np.nan)
    assert quality.assess(nan, LEADS, 500)["score"] == 0.0
    assert quality._spans(np.array([1, 1, 0, 1, 1, 1], bool), 3) == [(3, 6)]
