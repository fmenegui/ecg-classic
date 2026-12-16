"""Exercise the paired analysis, process split and exact case identity without a model download."""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.pmcardio import full_recovery as runner
from benchmarks.pmcardio import paired_reliability as report
from hybrid import check_peaks as peaks


def sample(i, shift=0):
    q = dict(
        flags=["duration_assumed"] if i < 5 else [],
        review=i < 5,
        row_segments=3,
        segments=4,
        pulse=None,
        grid_cleaned=False,
        invalid_pixels=0,
        masked_spikes=0,
        score=i / 100,
    )
    lead = {k: dict(pcc=0.93, snr=11.0 + shift, rmse=0.05) for k in report.LEADS}
    lead["_kaggle"] = {k: [100, 10] for k in report.LEADS}
    if i == 5:
        lead["I"] = None
    if i == 6:
        lead["II"]["snr"] = -1.0
    return dict(
        scenario="synthetic", image_id=i, layout=["6x2"], leads=lead, decisions=[dict(read=q, choice="original")]
    )


def test_paired(tmp_path):
    rows = []
    for folder in ["old", "new"]:
        loc = tmp_path / folder
        loc.mkdir()
        with zipfile.ZipFile(loc / "scores-2.zip", "w") as z:
            for model in ["hybrid", "classical"]:
                rows = [sample(i, int(folder == "new")) for i in range(1, 101)]
                z.writestr(model + ".json", json.dumps(dict(rows=rows, sha256="demo")))
    md = tmp_path / "meta.csv"
    pd.DataFrame(
        {"Image ID": range(1, 101), "ECG number of pages": 1, "ECG number of columns per page": 2, "ECG format": "6x2"}
    ).to_csv(md, index=False)
    a, m = report.read_trials(tmp_path / "old", tmp_path / "new", md, [2])
    assert len(a) == 3600 and len(m) == 3
    report.save(tmp_path / "tables", a, m, iterations=25)
    s = pd.read_csv(tmp_path / "tables" / "paired.csv")
    assert s.query("population=='all' and control=='baseline' and metric=='snr'").delta.item() == pytest.approx(
        1198 / 1200
    )
    assert set(s.n_ids) == {95, 100}
    c = pd.read_csv(tmp_path / "tables" / "coverage.csv")
    assert c[c.method == "flagged"].n.item() == 4
    assert c[c.method == "unflagged"].n.item() == 96
    assert (a.loc[a.fail == 1, "rmse"] == 0.2).all()
    with zipfile.ZipFile(tmp_path / "new" / "scores-2.zip", "w") as z:
        z.writestr("hybrid.json", json.dumps(dict(rows=rows[:-1], sha256="bad")))
    with pytest.raises(ValueError, match="duplicate"):
        report.read_trials(tmp_path / "old", tmp_path / "new", md, [2])


def test_parallel_prediction(tmp_path, monkeypatch):
    (tmp_path / "visual_data").mkdir()
    exams = [dict(paths=[str(i)], image_id=i, scenario="x") for i in range(1, 6)]

    def fake_predict(root, exams, dest, **kwargs):
        dest.mkdir()
        (dest / "raw").write_text(exams[0]["paths"][0])
        (dest / "predictions.json").write_text(json.dumps(dict(exams=[dict(**exams[0], pages=[dict(file="raw")])])))

    def fake_run(args):
        runner.worker(Path(args[3]), args[4], int(args[5]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.recovery, "predict", fake_predict)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    runner.parallel_predict(tmp_path, "hybrid", exams)
    out = tmp_path / "hybrid"
    for i, item in enumerate(json.loads((out / "predictions.json").read_text())["exams"], 1):
        assert item["image_id"] == i
        assert (out / item["pages"][0]["file"]).read_text() == str(i)


def test_extrema():
    y = np.zeros(32)
    y[10] = 10
    y[23] = -6
    assert [r["bad"] for r in peaks.errors(y, y)] == [0, 0]
    a = y.copy()
    a[9:12] = np.nan
    assert sum(r["missing"] for r in peaks.errors(y, a)) == 1
    assert np.isnan(peaks.estimate(np.zeros((1, 5, 5)), np.zeros((1, 3, 3)), -10)).all()
