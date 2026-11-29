"""The print kit end to end (records chosen away from the evaluation ECGs, pages drawn, a photo of
a printed page read back to its ground truth through the ArUco markers) and the offline Kaggle
submission (test.csv in, submission.csv out, time budget modes, value cutting and filling)."""

import csv
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kit"))
sys.path.insert(0, str(ROOT))

from ecgdig.synth import synth_signals  # noqa: E402


@pytest.fixture
def kit_mod(monkeypatch):
    pytest.importorskip("matplotlib")
    import make_kit as MK

    rng = np.random.default_rng(0)
    monkeypatch.setattr(MK, "_record", lambda fn, cache: synth_signals(np.random.default_rng(abs(hash(fn)) % 1000)))
    monkeypatch.setattr(MK, "_lead2_matches", lambda x, here: False)
    return MK, rng


def _db(path, n=6):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ecg_id", "patient_id", "strat_fold", "filename_hr"])
        w.writeheader()
        for i in range(n):
            w.writerow(
                dict(
                    ecg_id=900000 + i,
                    patient_id=5000 + i // 2,
                    strat_fold=1 + i % 3,
                    filename_hr=f"records500/x/{i}_hr",
                )
            )


def test_make_kit_and_read_photo(kit_mod, tmp_path, monkeypatch):
    MK, _ = kit_mod
    import read_photo as RP

    out = tmp_path / "kit"
    out.mkdir()
    _db(out / "db.csv")
    recs = MK.choose_records(out / "db.csv", {1, 2, 3}, 2, 0, tmp_path)
    assert len(recs) == 2 and recs[0]["patient_id"] != recs[1]["patient_id"]  # one record per patient
    monkeypatch.setattr(
        sys, "argv", ["make_kit.py", "--out", str(out), "--pages", "2", "--folds", "1-3", "--db", str(out / "db.csv")]
    )
    MK.main()
    assert (out / "kit.pdf").stat().st_size > 10000
    man = list(csv.DictReader(open(out / "manifest.csv")))
    assert len(man) == 2
    gt = json.loads((out / "gt" / "page_0000.json").read_text())
    assert gt["segments"] and len(gt["markers"]) == 4
    # "photograph" page 0: draw it again as an image, warp it, read it back
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(MK.PAGE_W / 25.4, MK.PAGE_H / 25.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, MK.PAGE_W)
    ax.set_ylim(MK.PAGE_H, 0)
    ax.axis("off")
    rec = dict(recs[0], signal=np.load(out / "gt" / "page_0000.npz")["signals"])
    MK.draw_page(ax, 0, rec, gt["plan"], "ecgdig-kit")
    fig.savefig(tmp_path / "page.png", dpi=150)
    plt.close(fig)
    img = cv2.imread(str(tmp_path / "page.png"))
    h, w = img.shape[:2]
    M = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([[60, 40], [w + 30, 10], [w - 20, h + 70], [30, h + 25]]),
    )
    cv2.imwrite(str(tmp_path / "photo.jpg"), cv2.warpPerspective(img, M, (w + 100, h + 100), borderValue=(90, 90, 90)))
    cv2.imwrite(str(tmp_path / "blank.png"), np.full((300, 400, 3), 255, np.uint8))
    res = tmp_path / "read"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "read_photo.py",
            "--gt",
            str(out / "gt"),
            "--out",
            str(res),
            str(tmp_path / "photo.jpg"),
            str(tmp_path / "blank.png"),
            str(tmp_path / "none.png"),
        ],
    )
    RP.main()
    j = json.loads((res / "photo.json").read_text())
    assert j["page"] == 0 and j["markers"] == 4 and j["reproj_rms_px"] < 2.0
    assert (res / "photo_flat.png").exists() and len(j["segments"]) == len(gt["segments"])
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", ["make_kit.py", "--out", str(out), "--pages", "10", "--first-page", "245"])
        MK.main()


def test_kit_page_plans(kit_mod):
    import random

    MK, _ = kit_mod
    plans = [MK.page_plan(p, random.Random(p)) for p in range(len(MK.LAYOUTS) * 2)]
    assert {p["layout"] for p in plans} == set(MK.LAYOUTS)
    assert all(p["grid"] in MK.GRIDS for p in plans)


@pytest.fixture
def kaggle_comp(tmp_path):
    from ecgdig.synth import render

    rng = np.random.default_rng(4)
    img, _, _ = render(synth_signals(rng), rng, ppmm=6.0, degrade="none")
    (tmp_path / "test").mkdir()
    cv2.imwrite(str(tmp_path / "test" / "77.png"), img)
    cv2.imwrite(str(tmp_path / "test" / "78.png"), np.zeros((4, 4, 3), np.uint8))  # unreadable
    rows = [("77", "II", 500, 5000), ("77", "I", 500, 1250), ("77", "V6", 250, 625), ("78", "II", 500, 5000)]
    with open(tmp_path / "test.csv", "w") as f:
        f.write("id,lead,fs,number_of_rows\n" + "".join(f"{a},{b},{c},{d}\n" for a, b, c, d in rows))
    return tmp_path


def _submission(monkeypatch, comp, **env):
    monkeypatch.setenv("ECG_COMP_DIR", str(comp))
    monkeypatch.setenv("ECG_OUT", str(comp / "submission.csv"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sys.path.insert(0, str(ROOT / "kaggle"))
    import submission

    return importlib.reload(submission)


def test_kaggle_submission_end_to_end(kaggle_comp, monkeypatch):
    import pandas as pd

    S = _submission(monkeypatch, kaggle_comp)
    S.main()
    sub = pd.read_csv(kaggle_comp / "submission.csv")
    assert len(sub) == 5000 + 1250 + 625 + 5000
    assert sub["id"].iloc[0] == "77_0_II" and np.isfinite(sub["value"]).all()
    v77 = sub[sub["id"].str.startswith("77_")]["value"].to_numpy()
    v78 = sub[sub["id"].str.startswith("78_")]["value"].to_numpy()
    assert np.abs(v77).max() > 0.2 and np.all(v78 == 0)  # failed image: zeros


def test_kaggle_submission_helpers(kaggle_comp, monkeypatch):
    S = _submission(monkeypatch, kaggle_comp)
    assert S._comp_dir() == str(kaggle_comp)
    np.testing.assert_array_equal(S._fill(np.array([np.nan, 1.0, np.nan, 3.0, np.nan])), [1, 1, 2, 3, 3])
    assert not S._fill(np.full(3, np.nan)).any()
    sig = np.full(5000, np.nan)
    sig[1250:2500] = np.linspace(0, 1, 1250)
    v = S._lead_values(sig, 250.0, 625, long_lead=False)  # 2.5 s from where it was printed
    assert len(v) == 625 and abs(v[0]) < 0.01 and abs(v[-1] - 1) < 0.01
    assert not S._lead_values(np.full(5000, np.nan), 500.0, 1250, False).any()
    assert len(S._lead_values(sig, 500.0, 6000, long_lead=True)) == 6000
    S.MODELS = {}
    assert S._mode(100.0, 5) == "classical" and S._mode(1.0, 5) == "skip"
    S.MODELS = {"row_model": "x"}
    S.N_WORKERS = 1
    assert S._mode(1e6, 3) == "hybrid" and S._mode(S.HYBRID_S, 3) == "classical"
    S.MODELS = {}
    img_id, res = S._one(("77", [("II", 500.0, 5000)], 1, S.time.time() - 1, 1))  # past the budget
    assert img_id == "77" and not res["II"].any()
    assert S._models() == {}


def test_cli_scripts_help():
    """Every command-line script parses its arguments (--help exits 0)."""
    import subprocess

    scripts = [
        "benchmarks/pmcardio/eval_pm.py",
        "benchmarks/pmcardio/fetch.py",
        "benchmarks/leaderboard.py",
        "kit/make_kit.py",
        "kit/read_photo.py",
        "hybrid/train_gpu.py",
        "hybrid/train_page.py",
        "hybrid/realstrips_build.py",
        "hybrid/eikstrips_build.py",
        "hybrid/startnet.py",
        "benchmarks/selector/fit.py",
        "benchmarks/litfl/run.py",
    ]
    for s in scripts:
        r = subprocess.run([sys.executable, s, "--help"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0 and "No module named" in r.stderr:
            continue  # optional dependency (torch) not installed here
        assert r.returncode == 0, (s, r.stderr[-300:])
