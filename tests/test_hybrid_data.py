"""Training-data builders of the hybrid reader (hybrid/): CPU crop generators, real-strip labelling
(the true signal placed with the reader's geometry), the strip-set builders end to end on a fake
archive, and the pure helpers of the ecg-image-kit builder."""

import io
import os
import sys
import zipfile

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "hybrid"), os.path.join(ROOT, "benchmarks", "physionet"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from ecgdig.layouts import LEADS  # noqa: E402
from ecgdig.synth import render, synth_signals  # noqa: E402


@pytest.fixture(scope="module")
def kaggle_page():
    """A synthetic page and its ground truth in the Kaggle training CSV format."""
    rng = np.random.default_rng(8)
    sig = synth_signals(rng)
    img, shown, meta = render(sig, rng, ppmm=8.0, degrade="none")
    import pandas as pd

    df = pd.DataFrame({L: np.where(shown[i], sig[i], np.nan) for i, L in enumerate(LEADS)})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return img, sig, shown, buf.getvalue().encode()


def test_gen_sample():
    import gen

    for s in range(3):
        img, lab = gen.sample(np.random.default_rng(s), size=128)
        assert img.shape == (128, 128, 3) and img.dtype == np.uint8
        assert lab.shape == (128, 128) and lab.dtype == np.float32 and 0 < lab.mean() < 0.5


def test_rowgen_sample_xup():
    import rowgen

    img, lab = rowgen.sample(np.random.default_rng(1), size=256, xup=2)
    assert img.shape[0] == 256 and lab.shape == (256, img.shape[1])
    col = lab.sum(0)
    assert np.all((col == 0) | (np.abs(col - 1) < 1e-4))  # sparse label: one unit per column


def test_realstrips_labels(kaggle_page, tmp_path):
    import realstrips as RS

    img, sig, shown, csv = kaggle_page
    p = tmp_path / "gt.csv"
    p.write_bytes(csv)
    G = RS.load_gt(p)
    assert G.shape == (12, 5000) and np.isfinite(G[1]).sum() > 4900 and np.isnan(G[0, 2000])
    rect, segs, info = RS.page_labels(img, G)
    assert info["kept"] >= 0.8 * info["n_jobs"] and info["corr_median"] > 0.95
    assert all(abs(s["lag"]) <= 2 for s in segs)
    X, Y = RS.strips(rect, segs, np.random.default_rng(0), per_row=1, size=256)
    assert len(X) == len({s["row"] for s in segs}) and X.shape[1:] == (256, 256, 3)
    assert Y.shape == (len(X), 256, 256) and (Y.sum(1) > 0.5).mean() > 0.5
    X2, Y2 = RS.strips(rect, segs, np.random.default_rng(0), per_row=1, size=256, xup=2)
    assert Y2.shape[2] == 512
    assert RS.strips(rect, [], np.random.default_rng(0))[0].shape == (0, 512, 512, 3)
    RS.SUBSAMPLE[0] = False
    try:
        assert RS.page_labels(img, G)[2]["kept"] == info["kept"]
    finally:
        RS.SUBSAMPLE[0] = True


def test_best_lag_and_refine():
    import realstrips as RS

    t = np.arange(1000)
    g = np.sin(t / 15.0) + 0.3 * np.sin(t / 4.0)
    read = np.interp(t + 7.3, t, g)  # the reading shows the truth 7.3 samples later
    c, lag = RS._best_lag(read, g)
    assert c > 0.99 and lag == 7
    lf, sc = RS._refine(read, g, lag)
    assert abs(lf - 7.3) <= 0.05 and abs(sc - 1.0) < 0.02
    assert RS._best_lag(np.zeros(50), g[:50]) == (-2.0, 0)


def test_realstrips_build_holdout_and_work(kaggle_page):
    import realstrips_build as RB

    assert RB.is_holdout("10") and RB.is_holdout("1257259783") and not RB.is_holdout("11")
    img, _, _, csv = kaggle_page
    png = cv2.imencode(".png", img)[1].tobytes()
    rid, typ, got, info = RB._work(("11", "0001", png, csv, 3))
    assert got is not None and len(got[0]) == len(got[1]) and info["kept"] > 0
    _, _, bad, err = RB._work(("12", "0001", b"not a png", csv, 3))
    assert bad is None and "error" in err


class _FakeKZ:
    TYPES = ("0001", "0003")

    def __init__(self, data):
        self.data = data

    def open_zip(self, n=None):
        z = zipfile.ZipFile(io.BytesIO(self.data))
        return [zipfile.ZipFile(io.BytesIO(self.data)) for _ in range(n)] if n else z


def test_realstrips_build_main(kaggle_page, tmp_path, monkeypatch):
    """End to end on a fake archive: holdout records never become strips; chunks and DONE written;
    a second run with the cache reuses the finished set."""
    import realstrips_build as RB

    img, _, _, csv = kaggle_page
    png = cv2.imencode(".png", img)[1].tobytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for rid in ("11", "13", "15"):  # 15 is a holdout record (id % 5 == 0)
            z.writestr(f"train/{rid}/{rid}.csv", csv)
            z.writestr(f"train/{rid}/{rid}-0001.png", png)
    monkeypatch.setitem(sys.modules, "kaggle_zip", _FakeKZ(buf.getvalue()))
    out, cache = tmp_path / "out", tmp_path / "cache"
    argv = [
        "realstrips_build.py",
        "--out",
        str(out),
        "--workers",
        "1",
        "--readers",
        "2",
        "--chunk",
        "4",
        "--max-pages",
        "5",
        "--cache",
        str(cache),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    RB.main()
    assert out.is_symlink() and (out / "DONE").read_text() == "2"
    chunks = sorted(out.glob("chunk_*.npz"))
    assert chunks and sum(len(np.load(c, allow_pickle=True)["jpg"]) for c in chunks) > 0
    RB.main()  # cached: returns at once
    assert (out / "DONE").exists()


def test_pmstrips_build(tmp_path, monkeypatch, kaggle_page):
    """The PM-ECG-ID diagnostic builder (owner-approved exception): even Image IDs only."""
    import pandas as pd
    import pmstrips_build as PB

    img, sig, shown, _ = kaggle_page
    c, s = PB._slide(np.r_[np.full(100, np.nan), sig[1, :2000]], sig[1, :2000])
    assert c > 0.99 and s == 100
    assert PB._slide(sig[1, :50], sig[1, :50]) == (-2.0, 0)
    root = tmp_path / "root"
    (root / "img").mkdir(parents=True)
    cv2.imwrite(str(root / "img" / "a.png"), img)
    cuts = np.where(shown, sig, np.nan).T.astype(np.float32)  # (5000, 12)
    rh = sig[1][:, None].astype(np.float32)  # the rhythm strip (II)
    (tmp_path / "gt").mkdir()
    np.savez(tmp_path / "gt" / "leads.npz", **{"7": cuts})
    np.savez(tmp_path / "gt" / "rhythms.npz", **{"7": rh})
    pd.DataFrame({"Image relative path": ["img/a.png"], "Image ID": [4], "ECG ID": [7]}).to_csv(
        tmp_path / "meta.csv", index=False
    )
    pd.DataFrame({"p": ["img/a.png"]}).to_csv(tmp_path / "list.csv", index=False)
    path, got, info = PB._work((str(root / "img" / "a.png"), cuts, rh, 1))
    assert got is not None and info["kept"] >= 0.5 * info["n_jobs"]  # the builder's own bar
    assert PB._work(("missing.png", cuts, rh, 1))[1] is None
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pmstrips_build.py",
            "--root",
            str(root),
            "--gt",
            str(tmp_path / "gt"),
            "--meta",
            str(tmp_path / "meta.csv"),
            "--list",
            str(tmp_path / "list.csv"),
            "--out",
            str(out),
            "--workers",
            "1",
            "--chunk",
            "2",
        ],
    )
    PB.main()
    assert (out / "DONE").read_text() == "1" and list(out.glob("chunk_*.npz"))
    pd.DataFrame({"Image relative path": ["img/a.png"], "Image ID": [5], "ECG ID": [7]}).to_csv(
        tmp_path / "meta.csv", index=False
    )
    with pytest.raises(AssertionError):
        PB.main()


def test_eikstrips_helpers():
    import eikstrips_build as EB

    rng = np.random.default_rng(0)
    o = [EB.page_options(rng) for _ in range(20)]
    assert all(isinstance(x, dict) for x in o) and len({str(sorted(x.items())) for x in o}) > 1


def test_eik_page_segments():
    import eikstrips_build as EB

    xs = np.arange(100, 400, dtype=float)
    meta = dict(
        leads=[
            dict(lead_name="I", plotted_pixels=np.stack([np.full(300, 200.0), xs], 1).tolist()),
            dict(lead_name="II", plotted_pixels=np.stack([np.full(300, 205.0), xs + 400], 1).tolist()),
            dict(lead_name="V1", plotted_pixels=np.stack([np.full(300, 500.0), xs], 1).tolist()),
            dict(lead_name="V2", plotted_pixels=[[1.0, 2.0]]),
        ]
    )
    M = np.array([[1.0, 0, 5.0], [0, 1.0, -3.0]])
    segs = EB.page_segments(meta, 0.5, M)
    assert [s["lead"] for s in segs] == ["I", "II", "V1"]
    assert segs[0]["row"] == segs[1]["row"] == 0 and segs[2]["row"] == 1
    np.testing.assert_allclose(segs[0]["y"], (200 - 0.5 + 0.5) * 0.5 - 0.5 - 3.0)
    assert EB.page_segments(dict(leads=[]), 1.0, M) == []


def _eik_clone():
    import glob

    for c in (
        [os.environ.get("ECGDIG_EIK", "")]
        + glob.glob("/tmp/claude-0/**/ecg-image-kit", recursive=True)
        + glob.glob("/tmp/claude-0/*/*/scratchpad/eik")
    ):
        if c and os.path.isdir(os.path.join(c, "codes", "ecg-image-generator", "TemplateFiles")):
            return c
    return ""


EIK = _eik_clone()


@pytest.mark.skipif(not EIK, reason="ecg-image-kit clone not on this machine (ECGDIG_EIK)")
def test_eik_work(tmp_path):
    """One ecg-image-kit page rendered and cut into labelled strips; the label lies on the ink."""
    pytest.importorskip("wfdb")
    import eikstrips_build as EB

    bank = tmp_path / "bank.npy"
    np.save(bank, np.stack([synth_signals(np.random.default_rng(1))]).astype(np.float32))
    gen_dir = os.path.join(EIK, "codes", "ecg-image-generator")
    got, o = EB._work((gen_dir, str(bank), 0, 5, 1, str(tmp_path)))
    assert got is not None, o
    jp, h = got
    im = cv2.imdecode(np.frombuffer(jp[0], np.uint8), cv2.IMREAD_GRAYSCALE)
    c = np.flatnonzero(np.isfinite(h[0]))
    assert len(c) > 100
    dark = im[np.clip(np.round(h[0][c]).astype(int), 0, im.shape[0] - 1), c]
    assert np.median(dark) < 160  # the label sits on the trace ink
    bad, err = EB._work((gen_dir, str(tmp_path / "missing.npy"), 0, 5, 1, str(tmp_path)))
    assert bad is None and "error" in err
