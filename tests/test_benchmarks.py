"""Benchmark pipeline end to end on fake databases built from synthetic pages: both metrics
(Kaggle verbatim and PMcardio-style) against hand-computed cases, the PM-ECG-ID evaluator
(processes, cache, rescore, oracle layout, empty shard), merge, paired comparisons and the
development leaderboard table."""
import json
import os
import runpy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "benchmarks", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib.util  # noqa: E402

import metrics as MT  # noqa: E402


def _load(name, path):
    """A script module by path (benchmarks/compare.py and benchmarks/pmcardio/compare.py share a name)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eval_pm = _load("eval_pm", ROOT / "benchmarks" / "pmcardio" / "eval_pm.py")
C = _load("compare", ROOT / "benchmarks" / "compare.py")
LB = _load("leaderboard", ROOT / "benchmarks" / "leaderboard.py")

from ecgdig.layouts import LEADS, LIBRARY  # noqa: E402
from ecgdig.synth import render, synth_signals  # noqa: E402


# ----------------------------------------------------------------------------------- metrics


def test_kaggle_metric_cases():
    t = np.arange(5000) / 500
    g = np.full((12, 5000), np.nan)
    g[1] = np.sin(2 * np.pi * 1.1 * t)
    lin, per = MT.kaggle_image_snr(g, g.copy(), 500)
    assert lin == MT.PERFECT_SCORE and set(per) == {"II"}
    p = g.copy(); p[1] = np.roll(g[1], 20) + 0.3                    # shifted 40 ms and offset: both removed
    lin2, _ = MT.kaggle_image_snr(g, p, 500)
    assert 10 * np.log10(lin2) > 20
    lin3, _ = MT.kaggle_image_snr(g, np.full_like(g, np.nan), 500)    # nothing read: zeros
    assert lin3 == pytest.approx(1.0)
    assert MT.compute_snr(0.0, 1.0) == 0 and MT.compute_snr(1.0, 0.0) == MT.PERFECT_SCORE
    assert MT.kaggle_score([1.0, 99.0]) == pytest.approx(10 * np.log10(50))
    assert np.isnan(MT.kaggle_score([])) and MT.kaggle_score([0.0]) == -384.0


def test_pm_metric_cases():
    t = np.arange(5000) / 500
    s = np.sin(2 * np.pi * 1.3 * t) + 0.2 * np.sin(2 * np.pi * 7 * t)
    gt = np.full((12, 5000), np.nan); gt[0, :1250] = s[:1250]; gt[1] = s
    pr = np.full((12, 5000), np.nan); pr[0] = np.roll(s, 30) + 1.0; pr[1, :1000] = s[:1000]
    out = MT.pm_image_metrics(gt, pr, 500)
    assert out["I"]["pcc"] > 0.99 and out["I"]["snr"] > 30         # shift and offset removed
    assert out["II"] is None                                          # covers < 50 % of the reference
    sm = MT.pm_summary([out])
    assert sm["leads"] == 2 and sm["failure"] == pytest.approx(0.5) and sm["snr"] == pytest.approx(out["I"]["snr"] / 2)
    assert MT.pm_lead_metrics(s[:100], np.full(100, np.nan)) is None
    assert MT.pm_best_shift(s[:100], np.full(5000, np.nan), 0, 10) is None


# ------------------------------------------------------------------------------ fake PM-ECG-ID

SCEN = ["photos_scan", "blur_3"]


@pytest.fixture(scope="module")
def fake_pm(tmp_path_factory):
    """Two scenarios x two ECGs, 3x4+1 pages, in the database's file layout."""
    import pandas as pd
    d = tmp_path_factory.mktemp("pm")
    root, gt = d / "visual_data", d / "gt"
    gt.mkdir()
    L, RH, rows = {}, {}, []
    lay = LIBRARY["3x4+1"]
    for e, ecg in enumerate(("e101", "e102")):
        rng = np.random.default_rng(101 + e)
        sig = synth_signals(rng)
        cuts = np.zeros((1250, 12), np.float32)
        for r in lay[:3]:
            for c, name in enumerate(r):
                cuts[:, LEADS.index(name)] = sig[LEADS.index(name), c * 1250:(c + 1) * 1250]
        L[str(ecg)] = cuts
        RH[str(ecg)] = sig[1][:, None].astype(np.float32)
        for si, sc in enumerate(SCEN):
            img, _, _ = render(sig, rng, ppmm=6.0, degrade="none" if si == 0 else "light", layout="3x4+1")
            if si == 1:
                img = cv2.GaussianBlur(img, (0, 0), 1.0)
            rel = f"{sc}/{ecg}_{si}.png"
            (root / sc).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / rel), img)
            rows.append({"Image relative path": rel, "ECG ID": ecg, "Image ID": 10 * e + si, "ECG format": "3x4+1R",
                         "ECG number of pages": 1, "Image page": 0, "ECG number of columns per page": 4,
                         "ECG number of rows per page": 3, "ECG number of rhythm leads": 1})
    np.savez(gt / "leads.npz", **L)
    np.savez(gt / "rhythms.npz", **RH)
    pd.DataFrame(rows).to_csv(d / "meta.csv", index=False)
    pd.DataFrame({"p": [r["Image relative path"] for r in rows]}).to_csv(d / "list.csv", index=False)
    return d


def _eval(d, out, monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["eval_pm.py", "--root", str(d / "visual_data"), "--gt", str(d / "gt"),
                                      "--meta", str(d / "meta.csv"), "--out", str(out), "--jobs", "1", *extra])
    eval_pm.main()
    return json.loads((out / "results.json").read_text())


def test_eval_pm_end_to_end(fake_pm, tmp_path, monkeypatch, capsys):
    out = tmp_path / "base"
    res = _eval(fake_pm, out, monkeypatch, "--list", str(fake_pm / "list.csv"))
    assert len(res["rows"]) == 4 and all(r["ok"] for r in res["rows"])
    summ = json.loads((out / "summary.json").read_text())
    assert summ["ALL"]["n"] == 4 and summ["ALL"]["snr"] > 12 and summ["ALL"]["fail"] < 0.1
    assert set(summ) == {"ALL", *SCEN}
    assert len(list((out / "cache").glob("*.pkl"))) == 4
    # rescore from the cache (no reading), oracle layout, a config value
    res2 = _eval(fake_pm, out, monkeypatch, "--rescore")
    assert len(res2["rows"]) == 4
    out3 = tmp_path / "oracle"
    res3 = _eval(fake_pm, out3, monkeypatch, "--oracle-layout", "--config", "synth=False", "--config", "pen=calibrate")
    assert res3["config"] == {"synth": False, "pen": "calibrate"}
    assert all(r["layout"] == ["3x4+1"] for r in res3["rows"])
    # an empty shard
    (tmp_path / "empty.csv").write_text("")
    res4 = _eval(fake_pm, tmp_path / "empty", monkeypatch, "--list", str(tmp_path / "empty.csv"))
    assert res4["rows"] == []
    # merge of shards, PM comparison, A/B
    shards = tmp_path / "art"
    for k, o in enumerate((out, out3)):
        (shards / f"s{k}").mkdir(parents=True)
        (shards / f"s{k}" / "results.json").write_text((o / "results.json").read_text())
    monkeypatch.setattr(sys, "argv", ["merge.py", str(shards), str(tmp_path / "merged")])
    runpy.run_path(str(ROOT / "benchmarks" / "pmcardio" / "merge.py"), run_name="__main__")
    assert len(json.loads((tmp_path / "merged" / "results.json").read_text())["rows"]) == 8
    md = C.pm(str(out / "results.json"), str(out3 / "results.json"))
    assert "4 ECGs in both" in md and "| ALL | 4 |" in md
    assert C.pm(str(out / "results.json"), str(tmp_path / "nothing.json")) == "no common ECG"
    capsys.readouterr()


def test_eval_pm_helpers():
    assert eval_pm.oracle_layout("3x4+1R", 1, 0, 4, 3, 1) == "3x4+1"
    assert eval_pm.oracle_layout("6x2", 2, 1, 1, 6, 0) == "6x1-prec"
    assert eval_pm.oracle_layout("3x4", 2, 0, 2, 3, 0)[0] == ["I", "aVR"]
    assert eval_pm.oracle_layout("3x4", 4, 2, 1, 3, 0) == "3x1-v13"
    with pytest.raises(ValueError):
        eval_pm.oracle_layout("12x1", 3, 0, 1, 12, 0)
    eval_pm._apply_flags("inkmodel.ROW_FLIP_TTA=False")
    path, o = eval_pm._digitize(("/nonexistent.png", {}))
    assert not o["ok"] and o["err"]


def test_eval_pm_external_reader(fake_pm, tmp_path, monkeypatch):
    """Readings of another digitizer (ECGDIG_EXTERNAL) are scored like ecgdig's."""
    p = fake_pm / "visual_data" / SCEN[0] / "e101_0.png"
    ext = tmp_path / "ext"
    ext.mkdir()
    sig = np.zeros((12, 5000), np.float32)
    np.savez(ext / f"{SCEN[0]}__e101_0.npz", leads=np.array(LEADS), signals=sig, layout="3x4+1")
    monkeypatch.setenv("ECGDIG_EXTERNAL", str(ext))
    _, o = eval_pm._digitize((str(p), {}))
    assert o["ok"] and o["layout"] == "3x4+1" and o["signals"].shape == (12, 5000)


# ------------------------------------------------------------------------------ Kaggle side


def _kres(path, vals):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(results=[dict(id=i, type=t, kaggle_lin=v, kaggle_fill_lin=v * 1.1)
                                             for (i, t), v in vals.items()])))


def test_kaggle_compare_and_leaderboard(tmp_path, fake_pm, monkeypatch):
    base = {("10", "0001"): 100.0, ("11", "0001"): 50.0, ("11", "0003"): 20.0}
    new = {k: v * 2 for k, v in base.items()}
    _kres(tmp_path / "b" / "results.json", base)
    _kres(tmp_path / "n" / "results.json", new)
    md = C.kaggle(str(tmp_path / "b"), str(tmp_path / "n"))
    assert "+3.01" in md and "holdout" in md and "| 0003 | 1 |" in md
    assert C.kaggle(str(tmp_path / "b"), str(tmp_path / "zz")) == "no common image"
    assert C._group("augmentation_blur_3") == "aug_blur" and C._group("photos_x") == "photos_x"
    # leaderboard table from two experiments' folders (no GitHub call)
    work = tmp_path / "work"
    for tag, vals in (("dev2-base", base), ("dev-new", new)):
        _kres(work / tag / "k" / "results.json", vals)
    import shutil
    pmres = next(fake_pm.parent.glob("**/base/results.json"), None)
    if pmres is not None:
        for tag in ("dev2-base", "dev-new"):
            (work / tag / "p").mkdir(parents=True)
            shutil.copy(pmres, work / tag / "p" / "pm_results.json")
    md = LB.table(work, ["dev2-base", "dev-new"], "dev2-base", {"dev-new": "doubled"})
    assert "**dev2-base**" in md and "doubled" in md and md.index("dev-new") < md.index("**dev2-base**")
    # main with collect() replaced (it lists the repository's artifacts with gh)
    monkeypatch.setattr(LB, "collect", lambda w: [t for t in ("dev2-base", "dev-new")
                                                   if shutil.copytree(work / t, w / t, dirs_exist_ok=True)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["leaderboard.py", "--out", str(tmp_path / "lb.md"), "--tags", "dev-new,dev2-base"])
    LB.main()
    assert "dev-new" in (tmp_path / "lb.md").read_text()


def test_leaderboard_collect(monkeypatch, tmp_path):
    arts = [dict(name="kfull-dev-a-merged", created_at="2026-11-01", workflow_run=dict(id=1)),
            dict(name="kfull-dev-a-merged", created_at="2026-11-02", workflow_run=dict(id=2)),
            dict(name="podeval-dev-a-123-0", created_at="2026-11-02", workflow_run=dict(id=3)),
            dict(name="other", created_at="2026-11-02", workflow_run=dict(id=4))]
    got = []
    monkeypatch.setattr(LB, "_artifacts", lambda: arts)
    monkeypatch.setattr(LB, "_download", lambda a, d: got.append((a["workflow_run"]["id"], d.name)))
    assert LB.collect(tmp_path) == ["dev-a"]
    assert sorted(got) == [(2, "k"), (3, "p")]
