"""ecgdig/scope.py: the per-call caches are transparent (same results with and without them),
never outlive a call, never hand out an object the cache keeps, and key on content and switches."""

import importlib

import numpy as np
import pytest

from ecgdig import Config, digitize, scope

dg = importlib.import_module("ecgdig.digitize")
FLAG = [1]


def _counting():
    calls = []

    @scope.memo(flags=lambda: FLAG[0])
    def f(a, k=1):
        calls.append(1)
        return {"sum": np.asarray(a).sum() * k, "arr": np.asarray(a) * k}

    return f, calls


def test_memo_only_inside_a_call():
    f, calls = _counting()
    x = np.arange(5)
    f(x)
    f(x)
    assert len(calls) == 2 and not f.cache
    with scope.call():
        f(x)
        f(x.copy())  # same content, other object: a hit
        assert len(calls) == 3 and scope.active()
        with scope.call():  # nested calls share the outermost scope
            f(x)
        assert len(calls) == 3 and f.cache
    assert not f.cache and not scope.active()


def test_memo_keys_on_content_args_and_flags():
    f, calls = _counting()
    x = np.arange(5)
    with scope.call():
        f(x)
        f(x, k=2)
        f(x.astype(np.float32))  # same values, other dtype
        y = x.copy()
        y[0] = 9
        f(y)
        FLAG[0] = 2
        f(x)
        FLAG[0] = 1
        f(x)
    assert len(calls) == 5


def test_memo_results_are_private():
    f, calls = _counting()
    x = np.arange(5)
    with scope.call():
        r1 = f(x)
        r1["arr"][:] = -1  # the caller writes into its result
        r2 = f(x)
        assert len(calls) == 1 and r2["arr"].tolist() == [0, 1, 2, 3, 4]
        r2["arr"][:] = -2
        assert f(x)["arr"].tolist() == [0, 1, 2, 3, 4]


def test_uncacheable_arguments_fall_through():
    calls = []

    @scope.memo()
    def g(obj):
        calls.append(1)
        return 1

    with scope.call():
        g(object())
        g(object())
        g(float("nan"))
        g(float("nan"))  # NaN never equals NaN: a miss, which is safe
    assert len(calls) == 4


def test_scope_cleared_after_an_exception():
    f, _ = _counting()
    with pytest.raises(ValueError), scope.call():
        f(np.arange(3))
        raise ValueError
    assert not f.cache and not scope.active()


def test_content_key_and_module_flags():
    k = scope.content_key
    assert k(True) != k(1) and k(1) != k(1.0) and k(np.float32(1)) != k(np.float64(1))
    assert k([1, (2, "a")]) == k([1, (2, "a")]) and k([1]) != k((1,))
    assert k({"a": np.zeros(2)}) == k({"a": np.zeros(2)})
    with pytest.raises(scope.Uncacheable):
        k(object())
    with pytest.raises(scope.Uncacheable):
        k([[[[[[1]]]]]])
    import ecgdig.extract as ex

    fl = dict(scope.module_flags("ecgdig.extract"))
    assert "ROW_CHAIN" in fl and all(isinstance(v, str) for v in fl.values())
    assert scope.module_flags(ex) == scope.module_flags("ecgdig.extract")
    # state lists holding arrays are not switches
    old = dg._PRE[0]
    dg._PRE[0] = (np.zeros(3),)
    try:
        assert "_PRE" not in dict(scope.module_flags("ecgdig.digitize"))
    finally:
        dg._PRE[0] = old


@pytest.fixture(scope="module")
def page():
    from ecgdig.synth import render, synth_signals

    rng = np.random.default_rng(6)
    img, _, _ = render(synth_signals(rng), rng, ppmm=6.0, degrade="medium")
    return img


def test_memo_is_transparent(page, monkeypatch):
    """The same reading with every memoized stage forced to recompute."""
    import ecgdig.colalign as ca
    import ecgdig.extract as ex
    import ecgdig.geometry as ge
    import ecgdig.ocr as oc

    a = digitize(page, Config(restore="classical"))
    for mod, name in (
        (ca, "col_align"),
        (oc, "read_label"),
        (oc, "read_speed"),
        (ge, "paper_mask"),
        (ex, "find_pulses"),
        (ex, "trace_likeness"),
    ):
        w = getattr(mod, name)
        assert hasattr(w, "uncached") and hasattr(w, "cache"), name
    monkeypatch.setattr(scope, "active", lambda: False)  # every cache off
    b = digitize(page, Config(restore="classical"))
    np.testing.assert_array_equal(np.nan_to_num(a["signals"], nan=-9), np.nan_to_num(b["signals"], nan=-9))
    assert a["layout"] == b["layout"]


def test_hits_happen_in_a_real_reading(page, tmp_path):
    """page_select reads the page twice: the second reading finds the first one's results."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import os
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    import tinymodels

    m = tinymodels.build(str(tmp_path))
    scope.STATS.update(hits=0, misses=0)
    digitize(page, Config(page_model=m["page"]))
    assert scope.STATS["misses"] > 0 and scope.STATS["hits"] > 0
