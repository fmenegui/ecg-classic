"""Replay the guard of ecgdig/classical_robust.py on two finished whole-database runs.

Both readings of every page are already scored (reader=default and reader=classical_robust without
the guard), and the guard only chooses between them, so its effect is computed without reading an
image. Pages of one exam that disagree are resolved lead by lead.

    python benchmarks/guard_replay.py --pm BASE_DIR ROBUST_DIR --kaggle BASE.json ROBUST.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecgdig.classical_robust import GOOD_READING, MIN_BEND_MM

LEADS = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()


def _num(v):
    return np.nan if v is None else float(v)


def _mean(q):
    v = [x or 0.0 for x in (q or {}).values()]
    return float(np.mean(v)) if v else 0.0


def swapped(residual, amplitude):
    """The robust arm kept the lattice reading: only that geometry has an amplitude and no polynomial residual."""
    return np.isnan(_num(residual)) and not np.isnan(_num(amplitude))


def rejected(residual, amplitude, first_quality, good=GOOD_READING, bend=MIN_BEND_MM):
    """The guard goes back to the first reading on this page."""
    return swapped(residual, amplitude) and (first_quality >= good or _num(amplitude) < bend)


def pm_rows(folder):
    out = {}
    for f in sorted(Path(folder).rglob("pm_results.json")):
        for r in json.loads(f.read_text())["rows"]:
            out[(r["scenario"], r["image_id"])] = r
    return out


def pm_exam(b, r, **kw):
    """SNR per lead of the two arms and of the guarded reader (a failed lead counts 0 dB)."""
    vb, vr = [{k: (x["leads"].get(k) or {}).get("snr", 0.0) for k in LEADS} for x in (b, r)]
    back = []
    for i, d in enumerate(r["diag"]):
        q = _mean(b["lead_quality"][i]) if i < len(b["lead_quality"]) else 0.0
        back.append(bool(d) and rejected(d["grid_res_mm"], d["grid_res_cell_mm"], q, **kw))
    new = {}
    for k in LEADS:
        pages = [i for i in range(len(back)) if k in (r["lead_quality"][i] or {})]
        first = all(back) if not pages or len(back) == 1 else back[pages[0]]
        new[k] = vb[k] if back and first else vr[k]
    return [list(v.values()) for v in (vb, vr, new)]


def pm(base, robust, **kw):
    b, r = pm_rows(base), pm_rows(robust)
    keys = sorted(set(b) & set(r))
    return keys, np.array([pm_exam(b[k], r[k], **kw) for k in keys]).mean(axis=2)


def kaggle(base, robust, **kw):
    b, r = [{(str(x["id"]), x["type"]): x for x in json.loads(Path(p).read_text())["results"]} for p in (base, robust)]
    keys = sorted(set(b) & set(r))
    out = []
    for k in keys:
        x, y = [z[k].get("kaggle_lin") or 0.0 for z in (b, r)]
        back = r[k]["ok"] and rejected(
            r[k].get("grid_residual"), r[k].get("grid_residual_cell"), _mean(b[k].get("lead_quality")), **kw
        )
        out.append((x, y, x if back else y))
    return keys, np.array(out)


def interval(a, ids, score, n=5000):
    """95% interval of guarded minus base, resampling records (all their images together)."""
    ids = np.asarray(ids)
    u = np.unique(ids)
    s = np.array([a[ids == i].sum(axis=0) for i in u])
    c = np.array([(ids == i).sum() for i in u])
    draws = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    d = np.array([np.diff(score(s[i].sum(axis=0) / c[i].sum())[[0, 2]])[0] for i in draws])
    return np.percentile(d, [2.5, 97.5])


def report(name, keys, a, ids, score):
    m = score(a.mean(axis=0))
    lo, hi = interval(a, ids, score)
    print(f"{name}: n={len(keys)}  first {m[0]:.3f}  no guard {m[1]:.3f}  guard {m[2]:.3f} dB", end="  ")
    print(f"guard - first {m[2] - m[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pm", nargs=2, metavar=("BASE", "ROBUST"))
    ap.add_argument("--kaggle", nargs=2, metavar=("BASE", "ROBUST"))
    ap.add_argument("--good", type=float, default=GOOD_READING)
    ap.add_argument("--bend", type=float, default=MIN_BEND_MM)
    args = ap.parse_args()
    kw = dict(good=args.good, bend=args.bend)
    if args.pm:
        keys, a = pm(*args.pm, **kw)
        report("PM-ECG-ID", keys, a, [k[1] for k in keys], lambda x: x)
    if args.kaggle:
        keys, a = kaggle(*args.kaggle, **kw)
        report("Kaggle official", keys, a, [k[0] for k in keys], lambda x: 10 * np.log10(np.maximum(x, 1e-12)))
