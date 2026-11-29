"""Optimised functions against their reference implementations (tests/reference.py: the code as
it was before each optimisation): the same results, exactly where the arithmetic is the same and
to the last ulps where only the summation order of a mass changed."""

import importlib
import os
import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.dirname(__file__))
import reference as REF  # noqa: E402

from ecgdig import extract, ocr  # noqa: E402

dg = importlib.import_module("ecgdig.digitize")


@pytest.fixture(scope="module")
def page_maps():
    """Binary and ink maps of a rectified synthetic page, from the reader itself."""
    from ecgdig import Config, digitize
    from ecgdig.synth import render, synth_signals

    rng = np.random.default_rng(4)
    img, _, _ = render(synth_signals(rng), rng, ppmm=8.0, degrade="medium")
    r = digitize(img, Config(), return_debug=True)
    return r["bin"], r["ink"], r["internals"]["rows"]


# ------------------------------------------------------------------ tracking


@st.composite
def runs_lists(draw):
    n = draw(st.integers(1, 40))
    cols = []
    for _ in range(n):
        k = draw(st.integers(0, 4))
        segs = []
        for _ in range(k):
            t = draw(st.integers(0, 200))
            b = t + draw(st.integers(0, 40))
            c = draw(st.floats(t, b, allow_nan=False))
            m = draw(st.floats(0.0, 30.0, allow_nan=False))
            segs.append((t, b, c, m))
        cols.append(segs)
    return cols


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    runs=runs_lists(),
    base=st.floats(0, 200),
    w_edge=st.sampled_from([0.0, 0.3]),
    rigid=st.booleans(),
    others=st.lists(st.floats(0, 200), max_size=3),
)
def test_viterbi_matches_reference_random(runs, base, w_edge, rigid, others):
    kw = dict(others=others, w_edge=w_edge, rigid=rigid, lw=3.0)
    assert extract.viterbi_track(runs, base, 10.0, **kw) == REF.viterbi_track_reference(runs, base, 10.0, **kw)


def test_viterbi_matches_reference_on_a_page(page_maps):
    """Real rows, with the ink bridge (D) on and off."""
    B, D, rows = page_maps
    H, W = B.shape
    for r, y in enumerate(rows):
        ya, yb = max(0, y - 120), min(H, y + 120)
        runs = extract.column_runs(B, D, ya, yb, 100, W - 100)
        others = [float(v) for i, v in enumerate(rows) if i != r]
        for kw in (dict(), dict(D=D, xa=100, bridge_ref=0.8, bridge_floor=0.1, rigid=True, w_edge=0.3)):
            a = extract.viterbi_track(runs, float(y), 10.0, others=others, lw=3.0, **kw)
            b = REF.viterbi_track_reference(runs, float(y), 10.0, others=others, lw=3.0, **kw)
            assert a == b


def test_column_runs_matches_reference(page_maps):
    B, D, rows = page_maps
    rng = np.random.default_rng(0)
    H, W = B.shape
    for _ in range(12):
        ya = int(rng.integers(0, H - 50))
        yb = ya + int(rng.integers(1, 200))
        xa = int(rng.integers(0, W - 50))
        xb = xa + int(rng.integers(1, 300))
        a = extract.column_runs(B, D, ya, yb, xa, min(xb, W))
        b = REF.column_runs_reference(B, D, ya, min(yb, H), xa, min(xb, W))
        assert len(a) == len(b)
        for ca, cb in zip(a, b):
            assert [(t, bt) for t, bt, _, _ in ca] == [(t, bt) for t, bt, _, _ in cb]
            np.testing.assert_allclose([c[2:] for c in ca], [c[2:] for c in cb], rtol=1e-12, atol=1e-9)
    assert extract.column_runs(B, D, 10, 10, 0, 5) == [[] for _ in range(5)]
    assert extract.column_runs(B, D, 0, 10, 5, 5) == []


# ------------------------------------------------------------------ OCR


def test_classify_word_matches_reference():
    """Rendered labels and random blobs: the grouped correlations give the same scores."""
    import cv2

    rng = np.random.default_rng(1)
    masks = []
    for txt in ("aVR", "V1", "V4", "II", "III", "aVF", "V6", "I", "x7"):
        im = np.zeros((40, 30 * len(txt) + 10), np.uint8)
        cv2.putText(im, txt, (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1, 2)
        masks.append(im > 0)
    masks += [rng.random((int(rng.integers(8, 40)), int(rng.integers(8, 90)))) > 0.6 for _ in range(15)]
    masks.append(np.zeros((10, 10), bool))
    for m in masks:
        assert ocr.classify_word(m) == REF.classify_word_reference(m)


# ------------------------------------------------------------------ numeric helpers


@settings(max_examples=100, deadline=None)
@given(st.integers(1, 12), st.integers(1, 9), st.floats(0.0, 0.9), st.integers(0, 2**31 - 1))
def test_nanmedian_axis_matches_numpy(n0, n1, nan_frac, seed):
    from ecgdig.geometry import _nanmedian_axis

    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n0, n1)).astype(np.float32)
    a[rng.random(a.shape) < nan_frac] = np.nan
    for axis in (0, 1):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(a, axis=axis)
        np.testing.assert_allclose(_nanmedian_axis(a, axis), ref.astype(np.float32), equal_nan=True, rtol=1e-6)


def test_nanmedian3x3_matches_scipy():
    import warnings

    from scipy.ndimage import generic_filter

    from ecgdig.geometry import _nanmedian3x3

    rng = np.random.default_rng(2)
    F = rng.normal(size=(9, 13))
    F[rng.random(F.shape) < 0.3] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = generic_filter(F, np.nanmedian, size=3, mode="nearest")
    np.testing.assert_allclose(_nanmedian3x3(F), ref, equal_nan=True)


@given(st.lists(st.booleans(), max_size=60))
def test_runs_helpers(mask):
    m = np.array(mask, bool)
    s, e = dg._runs_bool(m)
    s2, e2 = extract._runs(m)
    expect = []
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            expect.append((i, j))
            i = j
        i += 1
    assert list(zip(s.tolist(), (e - 1).tolist())) == expect
    assert list(zip(s2.tolist(), e2.tolist())) == expect


# ------------------------------------------------------------------ the segment driver


def test_run_jobs_order_and_fits(monkeypatch):
    """_run_jobs finishes the jobs in their own order, threads or not, and fits only what asked."""
    import types

    import ecgdig.synthesis as S

    calls = []

    def fake_fit(D, xg, yg, rad, **kw):
        calls.append(float(xg[0]))
        return xg + 1, yg

    monkeypatch.setattr(S, "synth_refine", fake_fit)
    log = []

    def job(j):
        if j == 3:
            return  # ends before its fit
        xg = np.array([float(j)])
        got = yield (xg, xg) if j % 2 == 0 else None
        log.append((j, None if got is None else float(got[0][0])))

    for threads in (1, 4):
        log.clear()
        calls.clear()
        cfg = types.SimpleNamespace(threads=threads, synth_max_shift=1.5, synth_order="sort")
        dg._run_jobs(job, list(range(7)), None, 1.0, cfg)
        assert log == [(0, 1.0), (1, None), (2, 3.0), (4, 5.0), (5, None), (6, 7.0)]
        assert sorted(calls) == [0.0, 2.0, 4.0, 6.0]

    def twice(j):
        yield None
        yield None

    with pytest.raises(RuntimeError):
        dg._run_jobs(twice, [0], None, 1.0, types.SimpleNamespace(threads=1, synth_max_shift=1, synth_order="sort"))
