"""Golden outputs: the reader's signals on fixed pages must not change (tests/golden/cases.py).

A speed-up or clean-up that is meant to keep the results is checked here. The stored outputs belong
to one environment, the library versions of requirements/golden.txt (recorded in
tests/golden/env.json): another OpenCV or numpy release can move the signals by millivolts, so in
any other environment the comparisons are skipped, with the differing versions as the reason, and
with ECGDIG_GOLDEN_REQUIRE_ENV=1 (CI) such an environment is a failure. In the golden environment
the signals must agree to within 1e-3 mV (other CPUs pick other SIMD kernels); with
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
REQUIRE_ENV = os.environ.get("ECGDIG_GOLDEN_REQUIRE_ENV", "") == "1"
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


def _golden_env():
    diff = cases.env_differences()
    if not diff:
        return
    why = "not the golden environment (requirements/golden.txt): " + ", ".join(
        f"{d} {cur} (golden {rec})" for d, rec, cur in diff
    )
    if REQUIRE_ENV:
        pytest.fail(why)
    pytest.skip(why)


def _compare(name, a, b, tol=1e-3):
    """Signals equal within `tol` mV with the same NaN mask; a CPU-sensitive case may differ on a
    small share of its samples (cases.CPU_SENSITIVE)."""
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: another set of samples is read"
    m = ~np.isnan(a)
    d = np.abs(a[m] - b[m])
    share, worst = float((d > tol).mean()) if d.size else 0.0, float(d.max(initial=0.0))
    allowed = cases.CPU_SENSITIVE.get(name, 0.0)
    assert share <= allowed, f"{name}: {share:.2%} of the samples differ by more than {tol} mV (worst {worst:.3f})"


def test_golden_env_matches_constraints():
    """tests/golden/env.json and requirements/golden.txt name the same versions."""
    pins = {}
    with open(os.path.join(os.path.dirname(__file__), os.pardir, "requirements", "golden.txt")) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                k, v = line.split("==")
                pins[k.strip().lower()] = v.strip()
    rec = cases.env_recorded()
    assert set(pins) == set(rec) == set(cases.ENV_MODULES.values())
    assert {k: cases._norm(v) for k, v in pins.items()} == {k: cases._norm(v) for k, v in rec.items()}


@pytest.mark.parametrize("name,spec,kw,needs", cases.CASES, ids=[c[0] for c in cases.CASES])
def test_golden(name, spec, kw, needs, request):
    if needs == "local" and not cases.local_available():
        pytest.skip("trained networks not on this machine")
    # a missing stored output is an error, not a skip: until Nov 29 .gitignore (*.npz) kept them
    # out of the repository and CI skipped every golden case without anyone noticing
    assert os.path.isfile(cases.path(name)), f"no stored output for {name} (tests/golden/make_golden.py)"
    _golden_env()
    tiny_dir = request.getfixturevalue("tiny") if needs == "tiny" else ""
    g = np.load(cases.path(name))
    r = cases.run(name, spec, kw, tiny_dir)
    assert r["layout"] == str(g["layout"])
    if EXACT:
        assert r["digest"] == str(g["digest"])
        return
    _compare(name, r["signals"], g["signals"])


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
    _golden_env()
    tiny_dir = request.getfixturevalue("tiny") if needs == "tiny" else ""
    g = np.load(cases.path(name))
    r = cases.run(name, spec, dict(kw, threads=3), tiny_dir)
    if EXACT:
        assert r["digest"] == str(g["digest"])
    else:
        _compare(name, r["signals"], g["signals"])


def test_compare_rule():
    """The comparison: exact cases allow no sample over the tolerance, CPU-sensitive ones a share."""
    a = np.zeros((2, 100), np.float32)
    b = a.copy()
    b[0, :3] = 0.5
    with pytest.raises(AssertionError, match="3.00% of the samples"):
        _compare("syn_3x4p1_none", a, b)
    _compare("litfl_0081", a, b)  # 1.5% <= 5%
    b[1, :] = np.nan
    with pytest.raises(AssertionError, match="another set of samples"):
        _compare("litfl_0081", a, b)
