"""Documentation scripts (scripts/): run on small inputs in a scratch copy of the repository layout
(they write into docs/ relative to themselves, so the real docs are never touched)."""

import json
import os
import runpy
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("matplotlib")


@pytest.fixture
def scratch(tmp_path):
    """tmp/{scripts,docs} with ecgdig linked: ROOT for the scripts is tmp."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "docs").mkdir()
    os.symlink(ROOT / "ecgdig", tmp_path / "ecgdig")
    os.symlink(ROOT / "benchmarks", tmp_path / "benchmarks")
    for f in (ROOT / "scripts").glob("*.py"):
        shutil.copy(f, tmp_path / "scripts" / f.name)
    return tmp_path


def _run(path, argv, monkeypatch, cwd):
    monkeypatch.setattr(sys, "argv", [str(path)] + [str(a) for a in argv])
    monkeypatch.chdir(cwd)
    runpy.run_path(str(path), run_name="__main__")


def test_eval_layouts(scratch, monkeypatch, capsys):
    from ecgdig.synth import make_dataset

    make_dataset(str(scratch / "syn"), n=2, seed=3, degrade="none", layout="mix")
    _run(scratch / "scripts" / "eval_layouts.py", [scratch / "syn"], monkeypatch, scratch)
    out = capsys.readouterr().out
    assert "correct layout" in out and "mean SNR" in out


def test_example_figure(scratch, monkeypatch):
    _run(scratch / "scripts" / "example_figure.py", ["3"], monkeypatch, scratch)
    assert (scratch / "docs" / "example.png").stat().st_size > 20000


def test_make_gallery(scratch, monkeypatch, tmp_path):
    import pandas as pd

    from ecgdig.layouts import LEADS, LIBRARY
    from ecgdig.synth import render, synth_signals

    rng = np.random.default_rng(9)
    sig = synth_signals(rng)
    img, _, _ = render(sig, rng, ppmm=6.0, degrade="none")
    (tmp_path / "pm" / "scan").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "pm" / "scan" / "img_1_page_0.png"), img)
    cuts = np.zeros((1250, 12), np.float32)
    for r in LIBRARY["3x4+1"][:3]:
        for c, nm in enumerate(r):
            cuts[:, LEADS.index(nm)] = sig[LEADS.index(nm), c * 1250 : (c + 1) * 1250]
    np.savez(tmp_path / "leads.npz", e1=cuts)
    pd.DataFrame(
        {"Image relative path": ["scan/img_1_page_0.png"], "ECG ID": ["e1"], "Image ID": [1], "ECG format": ["3x4+1R"]}
    ).to_csv(tmp_path / "meta.csv", index=False)
    _run(
        scratch / "scripts" / "make_gallery.py",
        [
            "--root",
            tmp_path / "pm",
            "--gt",
            tmp_path,
            "--meta",
            tmp_path / "meta.csv",
            "--out",
            tmp_path / "g",
            "scan/img_1_page_0.png:V2",
            "scan/img_1_page_0.png",
        ],
        monkeypatch,
        scratch,
    )
    assert len(list((tmp_path / "g").glob("*.png"))) >= 1


@pytest.mark.skipif(not os.environ.get("ECG_EXT"), reason="needs the Open-ECG-Digitizer and paper-ecg clones (ECG_EXT)")
def test_internet_figures(scratch, monkeypatch):
    (scratch / "docs" / "internet").mkdir()
    _run(scratch / "scripts" / "internet_figures.py", ["ge_scan"], monkeypatch, scratch)
    assert json.loads((scratch / "docs" / "internet" / "summary.json").read_text())
