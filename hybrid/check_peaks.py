"""Check local extrema of synthetic strip targets. No PM signals are loaded here."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate
from scipy.signal import find_peaks
from scipy.special import expit


def estimate(features, w, b):
    z = sum(correlate(plane, kernel, mode="constant") for plane, kernel in zip(features, w, strict=True)) + b
    p = expit(z)
    idx = p.argmax(0)
    span = np.arange(len(p))[:, None]
    support = np.abs(span - idx) <= 3
    y = (p * span * support).sum(0) / np.maximum((p * support).sum(0), 1e-10)
    return np.where(p.max(0) >= 0.30, y, np.nan)


def peaks(y):
    # Avoid spurious peaks across gaps. Both polarities count. The rendering
    # uses 2x horizontal enlargement and a vertical scale of 10 px/mm.
    domain = np.isfinite(y)
    e = np.diff(np.r_[0, domain, 0])
    for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1), strict=True):
        for polarity in (-1, 1):
            idx, _ = find_peaks(polarity * y[a:b], prominence=4, distance=10)
            for col in idx + a:
                yield col, polarity


def errors(y, pred):
    found = list(peaks(pred))
    used = set()
    for x, s in peaks(y):
        matches = [
            (abs(c - x), abs(pred[c] - y[x]), int(c)) for c, q in found if s == q and abs(c - x) <= 4 and c not in used
        ]
        if not matches:
            yield dict(col=x, polarity=s, missing=1, dx=None, dy=None, bad=1)
            continue
        dx, dy, c = min(matches)
        used.add(c)
        yield dict(col=x, polarity=s, missing=0, dx=dx, dy=dy, bad=int(dy > 3))


def run(work, adapter, dest):
    data = np.load(work / "start.npz")
    delta = json.loads(adapter.read_text())
    assert str(data["model"]) == delta["base_sha256"]
    w, b = data["w"][0], data["b"][0]
    cases = sorted(work.glob("holdout-*.npz"))
    assert len(cases) == 64
    rows = []
    for path in cases:
        arr = np.load(path)
        feat = arr["feat"].astype(np.float32)
        lab = arr["lab"].astype(np.float32)
        y = np.where(
            lab.sum(0) > 0.5, (lab * np.arange(lab.shape[0])[:, None]).sum(0) / np.maximum(lab.sum(0), 1e-7), np.nan
        )
        for name, k, bias in [
            ("base", w, b),
            ("refit", w + np.array(delta["dw"], np.float32).reshape(w.shape), b + np.float32(delta["db"][0])),
        ]:
            pred = estimate(feat, k, bias)
            r = list(errors(y, pred))
            rows.extend([dict(strip=path.stem, model=name, **row) for row in r])
    with dest.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in ["base", "refit"]:
        sub = [r for r in rows if r["model"] == name]
        print(
            name,
            len(sub),
            sum(r["missing"] for r in sub),
            sum(r["bad"] for r in sub),
            np.median([r["dy"] for r in sub if not r["missing"]]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work", type=Path, default=Path("features"))
    cli.add_argument("--adapter", type=Path, default=Path(__file__).with_name("row_delta.json"))
    cli.add_argument("--out", type=Path, default=Path("peaks.csv"))
    opt = cli.parse_args()
    run(opt.work, opt.adapter, opt.out)
