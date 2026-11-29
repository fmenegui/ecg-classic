"""Golden outputs: the reader's signals on fixed pages must not change (tests/golden/cases.py).

A speed-up or clean-up that is meant to keep the results is checked here. By default the signals
must agree to within 1e-3 mV everywhere (other CPUs and library builds round differently); with
ECGDIG_GOLDEN_EXACT=1 the md5 of the signals rounded to 1e-6 must match (same machine).
Cases with the trained networks run only where those files exist (ECGDIG_GOLDEN_MODELS)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "golden"))
sys.path.insert(0, os.path.dirname(__file__))
import cases  # noqa: E402

EXACT = os.environ.get("ECGDIG_GOLDEN_EXACT", "") == "1"
# memory-heavy (trainings, the 100 MB networks): with pytest-xdist run them on one worker
# (`-n 2 --dist loadgroup`), or two of them side by side exhaust a 7 GB machine
pytestmark = pytest.mark.xdist_group("heavy")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import tinymodels

    d = str(tmp_path_factory.mktemp("tiny"))
    tinymodels.build(d)
    return d


@pytest.mark.parametrize("name,spec,kw,needs", cases.CASES, ids=[c[0] for c in cases.CASES])
def test_golden(name, spec, kw, needs, request):
    if needs == "local" and not cases.local_available():
        pytest.skip("trained networks not on this machine")
    # a missing stored output is an error, not a skip: until Nov 29 .gitignore (*.npz) kept them
    # out of the repository and CI skipped every golden case without anyone noticing
    assert os.path.isfile(cases.path(name)), f"no stored output for {name} (tests/golden/make_golden.py)"
    tiny_dir = request.getfixturevalue("tiny") if needs == "tiny" else ""
    g = np.load(cases.path(name))
    r = cases.run(name, spec, kw, tiny_dir)
    assert r["layout"] == str(g["layout"])
    if EXACT:
        assert r["digest"] == str(g["digest"])
        return
    a, b = r["signals"], g["signals"]
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a)
    assert np.abs(a[m] - b[m]).max(initial=0.0) <= 1e-3


def test_tiny_models_contract(tiny):
    """The stand-ins follow the trained networks' I/O contract (names, shapes)."""
    import onnxruntime as ort

    x = np.random.default_rng(0).random((1, 3, 64, 96), dtype=np.float32)
    row = ort.InferenceSession(os.path.join(tiny, "row.onnx"), providers=["CPUExecutionProvider"])
    page = ort.InferenceSession(os.path.join(tiny, "page.onnx"), providers=["CPUExecutionProvider"])
    assert row.get_inputs()[0].name == "x" and row.get_outputs()[0].name == "logit"
    assert row.run(None, {"x": x})[0].shape == (1, 1, 64, 96)
    assert page.run(None, {"x": x})[0].shape == (1, 15, 64, 96)
    lg = row.run(None, {"x": x})[0][0, 0]
    np.testing.assert_allclose(lg, 40 * (1 - x[0].mean(0)) - 20, atol=1e-4)


THREAD_CASES = [
    c
    for c in cases.CASES
    if c[0] in ("syn_3x4p1_med", "syn_fold", "litfl_0081", "syn_restore", "tiny_page_syn", "real_hybrid_0002")
]


@pytest.mark.parametrize("name,spec,kw,needs", THREAD_CASES, ids=[c[0] for c in THREAD_CASES])
def test_golden_threads(name, spec, kw, needs, request):
    """The segment fits and the row-network strips in threads (Config.threads): the same reading."""
    if needs == "local" and not cases.local_available():
        pytest.skip("trained networks not on this machine")
    assert os.path.isfile(cases.path(name)), f"no stored output for {name}"
    tiny_dir = request.getfixturevalue("tiny") if needs == "tiny" else ""
    g = np.load(cases.path(name))
    r = cases.run(name, spec, dict(kw, threads=3), tiny_dir)
    if EXACT:
        assert r["digest"] == str(g["digest"])
    else:
        a, b = r["signals"], g["signals"]
        assert np.array_equal(np.isnan(a), np.isnan(b))
        m = ~np.isnan(a)
        assert np.abs(a[m] - b[m]).max(initial=0.0) <= 1e-3
