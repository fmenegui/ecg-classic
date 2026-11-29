"""Per-call caches of digitize() (speed-ups that must not change the reading): what is shared
between the readings of one page within one call, the switches each reading still sets, and that
nothing outlives the call. The outputs themselves are checked by tests/test_golden.py."""
import glob
import importlib
import os
import sys

import numpy as np
import pytest

from ecgdig import Config, digitize, scope
from ecgdig.synth import render, synth_signals

sys.path.insert(0, os.path.dirname(__file__))
dg = importlib.import_module("ecgdig.digitize")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import tinymodels
    return tinymodels.build(str(tmp_path_factory.mktemp("tiny")))


@pytest.fixture(scope="module")
def page():
    rng = np.random.default_rng(5)
    img, _, _ = render(synth_signals(rng), rng, ppmm=6.0, degrade="light")
    return img


def _count(monkeypatch, mod, name):
    f = getattr(mod, name)
    calls = []

    def w(*a, **k):
        calls.append(1)
        return f(*a, **k)
    monkeypatch.setattr(mod, name, w)
    return calls


def test_image_key():
    a = np.zeros((4, 5, 3), np.uint8)
    b = a.copy()
    assert dg._image_key(a) == dg._image_key(b)
    b[1, 1, 1] = 1
    assert dg._image_key(a) != dg._image_key(b)
    assert dg._image_key(a) != dg._image_key(a.astype(np.float32))
    assert dg._image_key("x.png") == ("path", "x.png")


def test_page_select_shares_preprocessing_and_networks(page, tiny, monkeypatch):
    from ecgdig import pagemodel
    rect_calls = _count(monkeypatch, dg, "rectify")
    page_calls = _count(monkeypatch, pagemodel, "_predict")
    seen = []
    core = dg._digitize_core

    def spy(cfg, *a, **k):
        seen.append((cfg.page_model, dg.NET_ORIENT[0]))
        return core(cfg, *a, **k)
    monkeypatch.setattr(dg, "_digitize_core", spy)
    r = digitize(page, Config(page_model=tiny["page"], row_model=tiny["row"]))
    assert r["page_select"]["chosen"] in ("network", "classical")
    assert len(rect_calls) == 1                      # the two readings share the rectification
    # every reading sets its own switches, even from the cache: the network reading orients
    # the page with the network, the classical one without
    assert all(no == (pm if pm else "") for pm, no in seen) and {pm for pm, _ in seen} == {"", tiny["page"]}
    n_distinct = len(page_calls)
    assert n_distinct <= 4                           # at most one per rotation of the page
    assert not dg._PREP_CACHE and not pagemodel._PRED_CACHE and not dg._ORIENT_CACHE


def test_row_cache_copies_and_clears(page, tiny, monkeypatch):
    from ecgdig import inkmodel
    runs = _count(monkeypatch, inkmodel, "_predict_row")
    with scope.call():                               # as inside a digitize() call
        y0a, Pa = inkmodel.predict_row(page, 300.4, tiny["row"], h=128, xup=1)
        Pa[:] = -1.0                                 # the caller may write into its copy
        y0b, Pb = inkmodel.predict_row(page, 300.2, tiny["row"], h=128, xup=1)   # same strip (rounded yc)
        assert y0a == y0b and len(runs) == 1 and Pb.min() >= 0.0
        inkmodel.predict_row(page, 310.0, tiny["row"], h=128, xup=1)
        assert len(runs) == 2
    assert not inkmodel._ROW_CACHE
    inkmodel.predict_row(page, 300.4, tiny["row"], h=128, xup=1)    # outside a call: not cached
    inkmodel.predict_row(page, 300.4, tiny["row"], h=128, xup=1)
    assert len(runs) == 4 and not inkmodel._ROW_CACHE


def test_caches_never_outlive_a_call(page, tiny):
    from ecgdig import inkmodel, pagemodel
    digitize(page, Config(row_model=tiny["row"], page_model=tiny["page"]))
    assert not scope.active()
    assert not (dg._PREP_CACHE or dg._ORIENT_CACHE or inkmodel._ROW_CACHE or pagemodel._PRED_CACHE)


def test_caches_cleared_after_an_error(monkeypatch):
    def boom(*a, **k):
        dg._PREP_CACHE["x"] = 1
        raise RuntimeError("no page")
    monkeypatch.setattr(dg, "_digitize_once", boom)
    with pytest.raises(RuntimeError):
        digitize(np.zeros((50, 50, 3), np.uint8), Config(photo_norm=False))
    assert not scope.active() and not dg._PREP_CACHE


def test_orientation_evidence_once_per_call(monkeypatch):
    """A weak 0/180 decision reads the page again from the same maps: the evidence is measured once."""
    calls = _count(monkeypatch, dg, "_orient_evidence")
    for f in sorted(glob.glob(os.path.join(ROOT, "benchmarks", "litfl", "images", "img_000*")))[:6]:
        calls.clear()
        r = digitize(f)
        if "orientation_checked" in r:
            assert len(calls) == 1
            return
    pytest.skip("no page with a weak orientation among the first LITFL pages")


def test_same_page_twice_in_one_call_reuses(page, monkeypatch):
    """restore_select-like double reading of the same array within one scope: one rectification."""
    rect_calls = _count(monkeypatch, dg, "rectify")
    with scope.call():
        a = dg._digitize_once(page, Config(photo_norm=False))
        b = dg._digitize_once(page.copy(), Config(photo_norm=False))
    assert len(rect_calls) == 1
    np.testing.assert_array_equal(np.nan_to_num(a["signals"], nan=-9), np.nan_to_num(b["signals"], nan=-9))
