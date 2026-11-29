"""Golden outputs: the reader's signals on fixed pages must not change (tests/golden/cases.py).

A speed-up or clean-up that is meant to keep the results is checked here, in three ways:

- **Same machine** (the default, and `make golden-exact`): the stored outputs were made in the golden
  environment (requirements/golden.txt, recorded in tests/golden/env.json); the signals must agree
  within 1e-3 mV, or md5-exact with ECGDIG_GOLDEN_EXACT=1. In another environment the comparisons
  skip, naming the differing versions (another OpenCV release moves the signals by millivolts);
  ECGDIG_GOLDEN_REQUIRE_ENV=1 makes that a failure.
- **Another CPU, golden environment** (ECGDIG_GOLDEN_CROSS_CPU=1, CI): numpy, OpenCV and
  onnxruntime pick SIMD kernels per CPU, which flips near-tie choices on short pieces of a lead
  (up to 0.7 mV on 18% of one LITFL page on a GitHub runner). Only the layout must match there; the
  share of differing samples is reported.
- **Differential** (ECGDIG_GOLDEN_DIR, CI): outputs of the parent commit's reader made on the same
  runner (make_golden.py --out); the current reader must match them md5-exact.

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
CROSS_CPU = os.environ.get("ECGDIG_GOLDEN_CROSS_CPU", "") == "1"
DIFFERENTIAL = bool(os.environ.get("ECGDIG_GOLDEN_DIR"))
if DIFFERENTIAL:
    EXACT = True  # same runner, same libraries: nothing may move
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
    if DIFFERENTIAL:
        return  # both readings were made here, in this environment
    diff = cases.env_differences()
    if not diff:
        return
    why = "not the golden environment (requirements/golden.txt): " + ", ".join(
        f"{d} {cur} (golden {rec})" for d, rec, cur in diff
    )
    if REQUIRE_ENV:
        pytest.fail(why)
    pytest.skip(why)


def _compare(name, a, b, tol=1e-3, cross_cpu=False):
    """Signals equal within `tol` mV with the same NaN mask. On another CPU (cross_cpu) only report
    how much differs: the layout, checked by the caller, is what must hold there."""
    assert a.shape == b.shape
    same_mask = np.array_equal(np.isnan(a), np.isnan(b))
    m = ~(np.isnan(a) | np.isnan(b))
    d = np.abs(a[m] - b[m])
    share, worst = float((d > tol).mean()) if d.size else 0.0, float(d.max(initial=0.0))
    msg = f"{name}: {share:.2%} of the samples differ by more than {tol} mV (worst {worst:.3f})"
    if cross_cpu:
        line = f"{msg}{'' if same_mask else '; NaN mask differs'}"
        print(f"[golden, other CPU] {line}")
        if os.environ.get("ECGDIG_GOLDEN_REPORT"):  # CI puts it in the job summary
            with open(os.environ["ECGDIG_GOLDEN_REPORT"], "a") as f:
                f.write(f"- {line}\n")
        return
    assert same_mask, f"{name}: another set of samples is read"
    assert share == 0.0, msg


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
    if DIFFERENTIAL and not os.path.isfile(cases.path(name)):
        pytest.skip("not read by the parent commit's reader (a case added since)")
    assert os.path.isfile(cases.path(name)), f"no stored output for {name} (tests/golden/make_golden.py)"
    _golden_env()
    tiny_dir = request.getfixturevalue("tiny") if needs == "tiny" else ""
    g = np.load(cases.path(name))
    r = cases.run(name, spec, kw, tiny_dir)
    assert r["layout"] == str(g["layout"])
    if EXACT:
        assert r["digest"] == str(g["digest"])
        return
    _compare(name, r["signals"], g["signals"], cross_cpu=CROSS_CPU)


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
    if DIFFERENTIAL and not os.path.isfile(cases.path(name)):
        pytest.skip("not read by the parent commit's reader (a case added since)")
    assert os.path.isfile(cases.path(name)), f"no stored output for {name}"
    _golden_env()
    tiny_dir = request.getfixturevalue("tiny") if needs == "tiny" else ""
    g = np.load(cases.path(name))
    r = cases.run(name, spec, dict(kw, threads=3), tiny_dir)
    if EXACT:
        assert r["digest"] == str(g["digest"])
    else:
        _compare(name, r["signals"], g["signals"], cross_cpu=CROSS_CPU)


def test_compare_rule(capsys):
    """The comparison: no sample over the tolerance; on another CPU a report, not a failure."""
    a = np.zeros((2, 100), np.float32)
    b = a.copy()
    b[0, :3] = 0.5
    with pytest.raises(AssertionError, match="1.50% of the samples"):
        _compare("x", a, b)
    _compare("x", a, b, cross_cpu=True)
    assert "1.50% of the samples" in capsys.readouterr().out
    b[1, :] = np.nan
    with pytest.raises(AssertionError, match="another set of samples"):
        _compare("x", a, b)
    _compare("x", a, a.copy())
