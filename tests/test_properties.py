"""Property-based tests (hypothesis): invariants that hold for any input, not just the examples
the other tests chose: the Einthoven projection, the two metrics, the isotonic helpers, the layout
library, the row-network decoder, the Kaggle kernel's value cutting."""

import importlib
import os
import sys

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import metrics as MT  # noqa: E402

from ecgdig import layouts, synthesis  # noqa: E402
from ecgdig.inkmodel import decode_columns  # noqa: E402

dg = importlib.import_module("ecgdig.digitize")
finite = st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32)


@settings(max_examples=60, deadline=None)
@given(
    arrays(np.float32, (12, 40), elements=finite), arrays(np.float32, (12, 40), elements=st.floats(0.0625, 1, width=32))
)
def test_einthoven_projection_closes_and_is_idempotent(sig, w):
    out = dg.einthoven_fuse(sig, w)
    np.testing.assert_allclose(out[0] - out[1] + out[2], 0, atol=1e-3)
    np.testing.assert_allclose(out[3] + out[4] + out[5], 0, atol=1e-3)
    np.testing.assert_array_equal(out[6:], sig[6:])  # precordial leads untouched
    again = dg.einthoven_fuse(out, w)
    np.testing.assert_allclose(again, out, atol=1e-4)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**31 - 1), st.floats(-3, 3), st.integers(-60, 60))
def test_kaggle_metric_ignores_offset_and_small_shift(seed, offset, shift):
    rng = np.random.default_rng(seed)
    t = np.arange(2500) / 500
    g = np.full((12, 2500), np.nan)
    g[1] = np.sin(2 * np.pi * rng.uniform(0.8, 2) * t) + 0.3 * np.sin(2 * np.pi * 9 * t)
    p = g.copy()
    p[1] = np.roll(g[1], shift) + offset
    lin, _ = MT.kaggle_image_snr(g, p, 500)
    lin0, _ = MT.kaggle_image_snr(g, g, 500)
    assert lin0 == MT.PERFECT_SCORE and lin > 1.0 and lin <= MT.PERFECT_SCORE
    assert MT.kaggle_score([lin]) <= 60.0 + 1e-9


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, 300, elements=st.floats(-2, 2)), st.floats(-5, 5))
def test_pm_lead_metrics_offset_invariant(g, off):
    if np.std(g) < 1e-3:
        return
    p = g + 0.01 * np.cos(np.arange(len(g)))
    a = MT.pm_lead_metrics(g, p)
    b = MT.pm_lead_metrics(g, p + off)
    assert a is not None and b is not None
    assert abs(a["snr"] - b["snr"]) < 1e-6 and abs(a["pcc"] - b["pcc"]) < 1e-9
    assert -1.0 <= a["pcc"] <= 1.0 and a["rmse"] >= 0
    q = p.copy()
    q[: int(0.6 * len(q))] = np.nan  # less than half covered: a failure
    assert MT.pm_lead_metrics(g, q) is None


@given(st.lists(st.floats(-100, 100), min_size=1, max_size=80))
def test_pav_is_isotonic_and_mean_preserving(y):
    v, lab = synthesis._pav(np.array(y))
    assert np.all(np.diff(v) >= -1e-9) and len(v) == len(y) == len(lab)
    assert abs(v.mean() - np.mean(y)) < 1e-6 * (1 + abs(np.mean(y)))


@given(st.lists(st.floats(0, 500), min_size=2, max_size=80))
def test_monotone_order_strictly_increasing(x):
    xs, ys = synthesis.monotone_order(np.array(x), np.arange(len(x), dtype=float))
    assert np.all(np.diff(xs) > 0) and len(xs) == len(ys) <= len(x)


def test_layout_library_is_consistent():
    for name, rows in layouts.LIBRARY.items():
        flat = [n for r in rows for n in r]
        assert flat and all(n in layouts.LEAD_NAMES for n in flat), name
        assert len(rows) >= 1 and all(len(r) >= 1 for r in rows), name
        if "cabrera" in name and any(n in ("aVR", "-aVR") for n in flat):
            assert "-aVR" in flat, name
    assert set(layouts.LIMB_COEF) <= set(layouts.LEAD_NAMES)


@given(arrays(np.float32, (12, 30), elements=finite))
def test_lead_signal_and_to_standard_round_trip(sig):
    for name in layouts.LEAD_NAMES:
        v = layouts.lead_signal(sig, name)
        std, w = layouts.to_standard(name, v)
        np.testing.assert_array_equal(w, sig[layouts.LEADS.index(std)])


@given(st.integers(2, 60), st.floats(0.0, 0.999), st.integers(5, 40))
def test_decode_columns_recovers_a_subpixel_label(H, frac, W):
    """A label of 1-f and f on two neighbouring rows decodes to row + f (the training label)."""
    i = H // 2 - 1
    P = np.zeros((H, W), np.float32)
    P[i, :] = 1 - frac
    P[i + 1, :] = frac
    y, conf = decode_columns(P, y0=7)
    np.testing.assert_allclose(y, 7 + i + frac, atol=1e-5)
    assert np.all(conf == max(frac, 1 - frac))


@given(st.lists(st.one_of(st.none(), st.floats(-5, 5)), min_size=1, max_size=50))
def test_kaggle_fill_is_finite_and_keeps_known(vals):
    sys.path.insert(0, os.path.join(ROOT, "kaggle"))
    os.environ.setdefault("ECG_COMP_DIR", ROOT)
    import submission as S

    v = np.array([np.nan if x is None else x for x in vals], float)
    out = S._fill(v)
    assert np.isfinite(out).all() and len(out) == len(v)
    known = np.isfinite(v)
    np.testing.assert_array_equal(out[known], v[known])
