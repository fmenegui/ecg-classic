"""benchmarks/litfl/gallery.py: the multi-method LITFL page from fake runs of two pages."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "litfl"))
import gallery  # noqa: E402

LEADS = gallery.LEADS


def _sig(seed, closed=True):
    rng = np.random.default_rng(seed)
    t = np.arange(5000) / 500
    I = np.sin(2 * np.pi * 1.2 * t) + 0.01 * rng.standard_normal(5000)
    II = 1.5 * np.sin(2 * np.pi * 1.2 * t + 0.3)
    III = II - I if closed else rng.standard_normal(5000)
    S = np.full((12, 5000), np.nan)
    S[0], S[1], S[2] = I, II, III
    S[3], S[4], S[5] = -(I + II) / 2, I - II / 2, II - I / 2
    S[6:] = np.sin(2 * np.pi * 1.2 * t)
    return S


def test_gallery_end_to_end(tmp_path):
    ref = {
        "images": {
            "0000": dict(
                file="img_0000", url="https://x/0.jpg", layout="3x4", rhythm=[], speed=25.0, gain=[10.0], duration=10.0
            ),
            "0001": dict(
                file="img_0001",
                url="https://x/1.jpg",
                layout="3x4+1",
                rhythm=["II"],
                speed=25.0,
                gain=[10.0],
                duration=10.0,
            ),
        }
    }
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    run = tmp_path / "run"
    (run / "img").mkdir(parents=True)
    (run / "sig").mkdir()
    results = []
    for pid, lay in (("0000", "3x4"), ("0001", "3x4+1")):
        cv2.imwrite(str(run / "img" / f"{pid}.jpg"), np.full((300, 600, 3), 255, np.uint8))
        S = _sig(int(pid))
        np.savez(
            run / "sig" / f"{pid}.npz",
            signals=S.astype(np.float32),
            **{f"seg_{n}_0": S[i] for i, n in enumerate(LEADS)},
        )
        results.append(
            dict(
                id=pid,
                ok=True,
                image=f"img/{pid}.jpg",
                layout=lay,
                rhythm=[] if lay == "3x4" else ["II"],
                speed=25.0,
                duration=10.0,
                gains=[10.0],
                check=dict(layout=True, speed=True, duration=True, gain=pid == "0000"),
                dup_II_nrmse=0.2,
                seconds=3.0,
            )
        )
    (run / "results.json").write_text(json.dumps(dict(summary={}, config={}, results=results)))
    ext = tmp_path / "ext"
    ext.mkdir()
    np.savez(ext / "0000.npz", signals=_sig(5, closed=False).astype(np.float32), layout=np.array("standard_3x4"))
    np.savez(ext / "0001.npz", signals=np.zeros((12, 5000), np.float32))  # a notebook's fallback: counts as not read
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks/litfl/gallery.py"),
            "--out",
            str(out),
            "--reference",
            str(tmp_path / "ref.json"),
            "--method",
            f"classical:ecgdig:{run}",
            "--method",
            f"oed:npz:{ext}:run 1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    S = json.loads((out / "summary.json").read_text())
    assert S["classical"]["read"] == 2 and S["classical"]["layout"] == [1.0, 2]
    assert S["classical"]["allok"] == [0.5, 2]  # page 0001 has the wrong gain
    assert S["classical"]["limb"][0] < 0.05  # closed trio
    assert S["oed"]["read"] == 1 and S["oed"]["layout"] == [0.5, 2]  # 0000 right, 0001 not read
    assert S["oed"]["limb"][0] > 0.5  # III is noise
    assert S["oed"]["speed"] == [None, 0]  # it reports no speed
    for m, pid, ext_ in (("classical", "0000", "jpg"), ("oed", "0000", "png")):
        assert (out / "img" / m / f"{pid}.{ext_}").is_file()
    assert not (out / "img" / "oed" / "0001.png").exists() and (out / "img" / "not-read.png").is_file()
    for page in ("index.html", "index.pt.html"):
        html = (out / page).read_text()
        assert "const DATA=" in html and "Open-ECG-Digitizer" in html


def test_coverage_against_the_reference_layout():
    S = np.full((12, 5000), np.nan)
    S[1] = 0.0  # II over the whole 10 s: its quarter of the grid and the rhythm strip
    assert gallery.coverage(S, "3x4+1") == 1.0 / 12
    assert gallery.coverage(S, "no such layout") is None
    assert gallery.coverage(np.zeros((12, 5000)), "3x4") == 1.0
