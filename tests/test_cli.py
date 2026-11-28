"""python -m ecgdig writes the csv, the json (debug arrays left out) and the debug image."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_cli_writes_outputs(tmp_path):
    sys.path.insert(0, str(ROOT))
    from ecgdig.synth import synth_signals, render
    rng = np.random.default_rng(1)
    img, _, _ = render(synth_signals(rng), rng, degrade="light")
    p = tmp_path / "page.png"
    cv2.imwrite(str(p), img)
    subprocess.run([sys.executable, "-m", "ecgdig", str(p), "-o", str(tmp_path / "out")], check=True, cwd=ROOT,
                   capture_output=True)
    meta = json.loads((tmp_path / "out.json").read_text())
    assert meta["layout"] and "bin" not in meta and "jobs" not in meta
    sig = np.loadtxt(tmp_path / "out.csv", delimiter=",", skiprows=1)
    assert sig.shape[1] == 13 and (tmp_path / "out_debug.jpg").exists()
