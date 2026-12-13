"""No real ECGs, labels, model downloads or external data needed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.pmcardio import recovery as bench
from ecgdig import exam


def page(layout, retry=False):
    return dict(
        layout=layout,
        leads=["I"],
        signals=np.ones((1, 1250)),
        signals_timed=np.ones((1, 1250)),
        segment_bounds={"I": [[0, 1249]]},
        recovery=dict(chosen="original", offset_pixels=None, errors=[], lattice_attempted=retry),
    )


@pytest.mark.parametrize(
    "layouts,expected",
    [
        (["3x1-limb"] * 4, ["3x1-limb", "3x1-aug", "3x1-v13", "3x1-v46"]),
        (["3x2-limb", "3x4+2"], ["3x2-limb", "3x2-prec"]),
        (["6x1-limb", "6x1-limb"], ["6x1-limb", "6x1-prec"]),
        (["6x1-limb", "6x1-prec"], ["6x1-limb", "6x1-prec"]),
        (["3x1-limb"] * 3, ["3x1-limb"] * 3),
        (["3x4", "3x4"], ["3x4", "3x4"]),
    ],
)
def test_page_order(monkeypatch, layouts, expected):
    def read(image, cfg):
        assert cfg.layout == expected[image] and layouts[image] != expected[image]
        assert cfg.nonrigid == ("lattice" if image % 2 else "cell")
        assert cfg.synth == bool(image % 2 == 0)
        assert not cfg.row_model and not cfg.page_model
        return page(cfg.layout), {}

    monkeypatch.setattr(exam, "_read", read)
    monkeypatch.setattr(exam, "digitize_classical_robust", lambda i: page(layouts[i], bool(i % 2)))
    results = exam.digitize_exam(range(len(layouts)))
    assert [r["layout"] for r in results] == expected
    for i, r in enumerate(results):
        if layouts[i] != expected[i]:
            assert r["recovery"]["previous_layout"] == layouts[i]
            assert r["signals"] is not r["signals_timed"]
    assert [r["layout"] for r in exam.digitize_exam(range(len(layouts)), ordered=False)] == layouts


def test_retry_failure_keeps_first_pass(monkeypatch):
    def read(image, **kw):
        assert kw == dict(row_model="row", page_model="page")
        return page("6x1-limb")

    def fail(*args):
        raise ValueError("bad grid")

    monkeypatch.setattr(exam, "digitize_robust", read)
    monkeypatch.setattr(exam, "_read", fail)
    first, second = exam.digitize_exam(["a", "b"], row_model="row", page_model="page")
    assert not first["recovery"]["errors"]
    assert second["layout"] == "6x1-limb" and "bad grid" in second["recovery"]["errors"][0]


def test_arguments():
    with pytest.raises(TypeError):
        exam.digitize_exam("one.jpg")
    with pytest.raises(ValueError):
        exam.digitize_exam([])
    with pytest.raises(ValueError):
        exam.digitize_exam(["one"], page_model="page")


def test_manifest_and_scoring(tmp_path, monkeypatch):
    data = tmp_path / "final_data"
    (data / "data").mkdir(parents=True)
    (tmp_path / "visual_data" / "sc").mkdir(parents=True)
    for name in ["a", "b"]:
        (tmp_path / "visual_data" / "sc" / name).touch()
    (data / "metadata.csv").write_text("Image relative path,Image ID,ECG ID,Image page\nsc/b,10,abc,1\nsc/a,10,abc,0\n")
    selection = tmp_path / "sel.csv"
    selection.write_text("path\nsc/b\n")
    with pytest.raises(ValueError, match="all pages"):
        bench.groups(tmp_path, selection)
    selection.write_text("path\nsc/b\nsc/a\n")
    groups = bench.groups(tmp_path, selection)
    assert groups[0]["paths"] == ["sc/a", "sc/b"]
    signal = np.sin(np.arange(1250) / 23)

    def predict(paths):
        assert paths[0].name == "a"
        return [dict(page("3x4"), signals=signal[None, :]), page("3x4")]

    monkeypatch.setattr(bench, "digitize_exam", predict)
    out = tmp_path / "out"
    bench.predict(tmp_path, groups, out)
    with pytest.raises(FileExistsError):
        bench.predict(tmp_path, groups, out)
    np.savez(data / "data" / "leads.npz", abc=np.stack([signal] * 12, axis=1))
    assert bench.score(tmp_path, out)["ALL"]["fail"] == pytest.approx(11 / 12)
    pg = json.loads((out / "predictions.json").read_text())["exams"][0]["pages"][0]
    f = out / pg["file"]
    assert hashlib.sha256(f.read_bytes()).hexdigest() == pg["sha256"]
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        bench.score(tmp_path, out)


def test_pm90_selection():
    sample = Path(bench.__file__).with_name("pm90.txt")
    spec = sample.read_text().strip().split(",")
    assert len(spec) == len({s.split(":")[1] for s in spec}) == 90
    assert len({s.strip().split(":")[0] for s in spec}) == 6
