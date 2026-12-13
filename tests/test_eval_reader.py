"""The reader=classical_robust adapter of the PM evaluator, and the recovery runner's failures."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def test_reader_key_routes_to_robust_and_keeps_bounds(monkeypatch):
    eval_pm = _load("eval_pm_t", "benchmarks/pmcardio/eval_pm.py")
    import ecgdig.classical_robust as cr

    fake = dict(
        leads=["I", "II"],
        signals=np.zeros((2, 50)),
        segment_bounds={"I": [[3, 40]], "II": [None]},
        layout="rows",
        quality={"score": 1.0},
        recovery={"chosen": "classic"},
    )
    seen = {}

    def robust(path):
        seen["path"] = path
        return dict(fake)

    monkeypatch.setattr(cr, "digitize_classical_robust", robust)
    path, out = eval_pm._digitize(("page.png", {"reader": "classical_robust"}))
    assert out["ok"], out.get("err")
    assert seen["path"] == "page.png"
    assert out["recovery"] == {"chosen": "classic"}
    assert list(out["seg"]["I"][0]) == [3, 40] and out["seg"]["II"][0] is None


def test_unknown_reader_is_a_failure_not_a_crash():
    eval_pm = _load("eval_pm_t2", "benchmarks/pmcardio/eval_pm.py")
    _, out = eval_pm._digitize(("page.png", {"reader": "nope"}))
    assert not out["ok"] and "unknown reader" in out["err"]


def test_recovery_runner_keeps_going_after_a_failed_page(tmp_path, monkeypatch):
    rec = _load("recovery_t", "benchmarks/pmcardio/recovery.py")
    data = tmp_path / "data"
    (data / "visual_data" / "s").mkdir(parents=True)
    for n in ("a.png", "b.png"):
        (data / "visual_data" / "s" / n).write_bytes(b"x")
    calls = []

    def reader(paths, **_):
        calls.append(paths)
        if len(calls) == 1:
            raise RuntimeError("no trace row found")
        return [
            dict(
                signals=np.zeros((1, 5)),
                signals_timed=np.zeros((1, 5)),
                layout="rows",
                leads=["I"],
                segment_bounds={},
                recovery={},
            )
        ]

    monkeypatch.setattr(rec, "digitize_exam", reader)
    exams = [dict(scenario="s", image_id=i, ecg=str(i), paths=[f"s/{n}"]) for i, n in enumerate(("a.png", "b.png"))]
    rec.predict(data, exams, tmp_path / "out")
    import json

    idx = json.loads((tmp_path / "out" / "predictions.json").read_text())
    assert len(calls) == 2
    assert idx["exams"][0]["pages"][0]["file"] is None and not idx["exams"][0]["pages"][0]["ok"]
    assert idx["exams"][1]["pages"][0]["file"]
