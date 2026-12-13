"""Evaluation on the training set of the Kaggle competition "PhysioNet - Digitization of ECG Images".

Format (checked with `run.py inspect`):
  train.csv               id, fs, sig_len (fs varies: 250, 500, 512, 1000 Hz; 10 s)
  train/<id>/<id>.csv     12 columns (I..V6), sig_len rows; empty where the lead is not shown
  train/<id>/<id>-NNNN.png  9 images of the same record (NNNN = capture type: render,
                          scans, phone photos etc.)

Metric: SNR per image = 10·log10(Σ signal² / Σ noise²) summed over the 12 leads, only on the
samples the paper shows. Two versions:
  - raw: no adjustment at all;
  - aligned: per lead, shift by up to ±0.2 s and remove the mean difference (what the
    competition metric and PhysioNet 2024 tolerate). It is a reimplementation: the official
    leaderboard may differ in details.
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmarks/metrics.py

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _snr_record(gt, pred, fs, align=True, max_shift_s=0.2):
    """gt, pred: (12, n) at the ground-truth fs. Returns (snr_db, per_lead)."""
    sig_p = noise_p = 0.0
    per = {}
    ms = int(round(max_shift_s * fs))
    for i, l in enumerate(LEADS):
        g = gt[i]
        m = np.isfinite(g)
        if m.sum() < 10:
            continue
        p = np.nan_to_num(pred[i], nan=0.0)
        gi = g[m]
        best = None
        # 1-sample step: with a coarse step (4 ms) the SNR of a render varies ~6 dB with a
        # 1 ms shift (steep QRS), which turns the comparison between versions into noise
        shifts = range(-ms, ms + 1) if align else [0]
        idx = np.nonzero(m)[0]
        for s in shifts:
            j = idx + s
            ok = (j >= 0) & (j < len(p))
            if ok.sum() < 0.8 * len(idx):
                continue
            pi = p[j[ok]]
            gg = gi[ok]
            if align:
                pi = pi - pi.mean() + gg.mean()
            e = float(((gg - pi) ** 2).sum())
            if best is None or e < best[0]:
                best = (e, float((gg**2).sum()), s)
        if best is None:
            continue
        noise_p += best[0]
        sig_p += best[1]
        per[l] = 10 * np.log10(best[1] / max(best[0], 1e-12))
    if sig_p == 0:
        return float("nan"), per
    return 10 * np.log10(sig_p / max(noise_p, 1e-12)), per


def _to_gt_grid(sig500, fs, n):
    """Resample the ecgdig output (500 Hz, starts at t=0) to the ground-truth fs and length."""
    out = np.full((12, n), np.nan)
    t_gt = np.arange(n) / fs
    t_me = np.arange(sig500.shape[1]) / 500.0
    for i in range(12):
        y = sig500[i]
        m = np.isfinite(y)
        if m.sum() < 2:
            continue
        v = np.interp(t_gt, t_me[m], y[m], left=np.nan, right=np.nan)
        # internal holes (unknown samples) stay unknown
        holes = ~np.isfinite(np.interp(t_gt, t_me, np.where(m, 0.0, np.nan)))
        v[holes] = np.nan
        out[i] = v
    return out


def _fill_windows(G, P):
    """Unknown predicted samples inside each ground-truth lead window: linear between known
    ones, constant at the ends (what kaggle/submission.py submits)."""
    Q = P.copy()
    for i in range(len(G)):
        idx = np.flatnonzero(np.isfinite(G[i]))
        if len(idx) < 2:
            continue
        v = P[i][idx]
        k = np.isfinite(v)
        if k.sum() >= 2:
            Q[i][idx] = np.interp(idx, idx[k], v[k])
    return Q


TYPES = ("0001", "0003", "0004", "0005", "0006", "0009", "0010", "0011", "0012")


def _load_gt(gt_p):
    gt_rows = list(csv.reader(open(gt_p)))
    hdr = gt_rows[0]
    G = np.full((12, len(gt_rows) - 1), np.nan)
    for k, l in enumerate(LEADS):
        if l in hdr:
            c = hdr.index(l)
            G[k] = [float(r[c]) if c < len(r) and r[c] != "" else np.nan for r in gt_rows[1:]]
    return G


def _work(job):
    """One image: digitize, measure, save signals (250 Hz) and an overlay."""
    import cv2

    from ecgdig import Config, digitize

    rid, typ, fs, img_p, gt_p, out, cfg_kw, keep_raw = job
    out = Path(out)
    rec = dict(id=rid, type=typ, fs=fs)
    t0 = time.monotonic()
    try:
        G = _load_gt(gt_p)
        n = G.shape[1]
        ext = os.environ.get("ECGDIG_EXTERNAL")
        if ext:  # readings of another digitizer (benchmarks/topsol), scored exactly like ecgdig's
            d_ = np.load(Path(ext) / f"{Path(img_p).stem}.npz", allow_pickle=True)
            r = dict(
                leads=list(d_["leads"]),
                signals=d_["signals"],
                layout=str(d_["layout"]),
                layout_rows=[],
                speed_mm_per_s=25.0,
                duration_s=10.0,
                gains={},
                debug_image=np.zeros((10, 10, 3), np.uint8),
            )
        elif cfg_kw.get("reader") == "classical_robust":  # opt-in reader (ecgdig/classical_robust.py)
            from ecgdig.classical_robust import digitize_classical_robust

            r = digitize_classical_robust(str(img_p))
            r.setdefault("layout_rows", [])
            r.setdefault("debug_image", None)
        else:
            r = digitize(str(img_p), Config(**{k: v for k, v in cfg_kw.items() if k != "reader"}), return_debug=True)
        S12 = np.full((12, r["signals"].shape[1]), np.nan)
        for k_, nm in enumerate(r["leads"]):  # a free layout may have names outside the 12
            if nm in LEADS:
                S12[LEADS.index(nm)] = r["signals"][k_]
        P = _to_gt_grid(S12, fs, n)
        it = r.get("internals", {})
        rec.update(
            ok=True,
            layout=r["layout"],
            rows=r["layout_rows"],
            speed=r["speed_mm_per_s"],
            speed_source=r.get("speed_source"),
            duration=r["duration_s"],
            duration_assumed=r.get("duration_assumed"),
            horizontal_scale=r.get("horizontal_scale"),
            gains=sorted(set(float(g) for g in r["gains"].values())),
            confidence=float((r.get("layout_info") or {}).get("confidence") or 0),
            ppmm=r.get("ppmm"),
            angle=r.get("angle"),
            rotation=r.get("rotation"),
            grid_residual=r.get("grid_residual_mm"),
            grid_residual_cell=r.get("grid_residual_cell_mm"),
            grid_snap=r.get("grid_snap_mm"),
            grid_fine=r.get("grid_fine_mm"),
            pulses_left=r.get("pulses_found"),
            pulses_right=r.get("pulses_right"),
            x0_rows=[float(v) for v in it.get("x0_rows", [])],
            scale_rows=[float(v) for v in it.get("scale_rows", [])],
            image_shape=list(cv2.imread(str(img_p)).shape[:2]),
            restore=r.get("restore"),
            # the reader's own score per lead (no ground truth), for abstention rules
            lead_quality={
                l: round(float(v.get("score", 0.0)), 3)
                for l, v in (((r.get("quality") or {}).get("leads")) or {}).items()
                if isinstance(v, dict)
            },
        )
        snr_raw, _ = _snr_record(G, P, fs, align=False)
        snr_al, per = _snr_record(G, P, fs, align=True)
        rec.update(snr_raw=snr_raw, snr=snr_al, per_lead=per)
        # the two reported conventions (benchmarks/metrics.py): official Kaggle metric and PMcardio
        import metrics as MT

        klin, kper = MT.kaggle_image_snr(G, P, fs)
        rec.update(
            kaggle_lin=float(klin),
            kaggle_db=float(10 * np.log10(max(klin, 1e-12))),
            kaggle_per_lead=kper,
            pm=MT.pm_image_metrics(G, P, fs),
        )
        # as the submission scores it: unknown samples inside each lead's window filled from
        # the nearest known ones (kaggle/submission.py _fill)
        kfill, _ = MT.kaggle_image_snr(G, _fill_windows(G, P), fs)
        rec.update(kaggle_fill_lin=float(kfill))
        # signals at 250 Hz (float16) for diagnosis outside the runner
        step = max(1, int(round(fs / 250)))
        (out / "sig").mkdir(exist_ok=True)
        np.savez_compressed(
            out / "sig" / f"{rid}-{typ}.npz",
            gt=G[:, ::step].astype(np.float16),
            pred=P[:, ::step].astype(np.float16),
            fs=fs / step,
        )
        d = r["debug_image"]
        if d is not None:  # the robust reader keeps no debug image
            sc = min(1.0, 900 / d.shape[1])
            cv2.imwrite(
                str(out / "img" / f"{rid}-{typ}.jpg"),
                cv2.resize(d, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 62],
            )
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=repr(e)[:200], trace=traceback.format_exc(limit=3)[-600:])
    rec["seconds"] = round(time.monotonic() - t0, 1)
    if keep_raw:
        import shutil

        (out / "raw").mkdir(exist_ok=True)
        shutil.copy(img_p, out / "raw" / f"{rid}-{typ}.png")
        shutil.copy(gt_p, out / "raw" / f"{rid}.csv")
    if not os.environ.get("PHYSIONET_KEEP_DATA"):
        try:
            Path(img_p).unlink()
        except OSError:
            pass
    print(
        rid,
        typ,
        rec.get("layout"),
        None if rec.get("snr") is None else round(rec["snr"], 2),
        rec.get("error", ""),
        flush=True,
    )
    return rec


def report_both(results):
    """Markdown with the two reported conventions: official Kaggle score (per type and all) and
    PMcardio-style SNR / PCC / failure / RMSE. An image that failed to digitize scores as all
    leads missing (Kaggle: zeros submitted -> linear SNR ~1; PMcardio: every lead a failure)."""
    import metrics as MT

    by = defaultdict(list)
    for r in results:
        by[r.get("type", "?")].append(r)
    L = [
        "### Kaggle metric (official) and PMcardio-style metrics",
        "",
        "| Type | n | Kaggle score (dB) | Kaggle, holes filled as submitted (dB) | PM SNR (dB) | PM PCC | PM failed leads | PM SNR w/o failures | PM RMSE w/o failures (mV) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def row(name, rs):
        kl = [r["kaggle_lin"] if r.get("ok") and "kaggle_lin" in r else 1.0 for r in rs]
        kf = [r.get("kaggle_fill_lin", r.get("kaggle_lin", 1.0)) if r.get("ok") else 1.0 for r in rs]
        pm = [r["pm"] if r.get("ok") and r.get("pm") else {l: None for l in MT.LEADS} for r in rs]
        s = MT.pm_summary(pm)
        return (
            f"| {name} | {len(rs)} | {MT.kaggle_score(kl):.2f} | {MT.kaggle_score(kf):.2f} | {s['snr']:.2f} | {s['pcc']:.3f} | "
            f"{100 * s['failure']:.1f}% | {s['snr_ok']:.2f} | {s['rmse_ok']:.3f} |"
        )

    for t in sorted(by):
        L.append(row(t, by[t]))
    L.append(row("**all**", results))
    L += [
        "",
        "Kaggle: 10·log10 of the mean LINEAR image SNR (official metric code, `benchmarks/metrics.py`). "
        "PMcardio: per lead ±0.5 s Pearson alignment, median offset; failure = missing or < 50% covered "
        "(PCC 0, SNR 0 dB).",
    ]
    return "\n".join(L)


def evaluate(a):
    import ast
    from concurrent.futures import ProcessPoolExecutor

    from run import download  # same download/CLI module

    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(exist_ok=True)
    cfg_kw = {}
    for kv in a.config:
        for part in kv.split():
            k, v = part.split("=", 1)
            try:
                cfg_kw[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                cfg_kw[k] = v
    cache = out / "data"
    meta_p = download("train.csv", cache)
    rows = list(csv.DictReader(open(meta_p)))
    random.Random(2026).shuffle(rows)
    ids = [x for x in getattr(a, "ids", "").split(",") if x]
    rows = [r for r in rows if r["id"] in ids] if ids else rows[: a.n]
    keep = getattr(a, "keep_raw", 5)
    results = []
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for ri, row in enumerate(rows):
            rid, fs = row["id"], float(row["fs"])
            try:
                gt_p = download(f"train/{rid}/{rid}.csv", cache / rid)
            except Exception as e:  # noqa: BLE001
                print("no ground truth", rid, e, flush=True)
                continue
            jobs = []
            for typ in TYPES:
                try:
                    p = download(f"train/{rid}/{rid}-{typ}.png", cache / rid)
                except Exception:  # noqa: BLE001
                    continue
                jobs.append((rid, typ, fs, str(p), str(gt_p), str(out), cfg_kw, ri < keep))
            results += list(ex.map(_work, jobs))
            (out / "results.json").write_text(json.dumps(dict(config=cfg_kw, results=results), indent=1, default=str))
    _report(out, results, cfg_kw)


def _report(out, results, cfg_kw):
    ok = [r for r in results if r.get("ok")]
    by = defaultdict(list)
    for r in ok:
        by[r["type"]].append(r)
    L = [
        "# PhysioNet (Kaggle): ecgdig SNR",
        "",
        f"{len({r['id'] for r in results})} records, {len(results)} images, {len(ok)} processed "
        f"({len(results) - len(ok)} exceptions). Config: {cfg_kw or 'default'}.",
        "",
        "SNR per image summed over the 12 leads on the shown samples. *Aligned*: up to ±0.2 s and mean "
        "removed per lead (reimplementation; the official leaderboard may differ).",
        "",
        "| Type | n | aligned SNR (mean) | median | raw SNR (mean) | most common layout | s/image |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in sorted(by):
        v = [r["snr"] for r in by[t] if np.isfinite(r["snr"])]
        vr = [r["snr_raw"] for r in by[t] if np.isfinite(r["snr_raw"])]
        lay = max(set(r["layout"] for r in by[t]), key=[r["layout"] for r in by[t]].count)
        L.append(
            f"| {t} | {len(by[t])} | {np.mean(v):.2f} dB | {np.median(v):.2f} | {np.mean(vr):.2f} | {lay} | "
            f"{np.mean([r['seconds'] for r in by[t]]):.1f} |"
        )
    allv = [r["snr"] for r in ok if np.isfinite(r["snr"])]
    if allv:
        wl = allv + [0.0] * (len(results) - len(ok))
        L += [
            "",
            f"**All: {np.mean(allv):.2f} dB (median {np.median(allv):.2f}).** Exceptions count as 0 dB "
            f"in the competition mean; with them: {np.mean(wl):.2f} dB.",
        ]
    L += ["", report_both(results)]
    perl = defaultdict(list)
    for r in ok:
        for l, v in r.get("per_lead", {}).items():
            perl[l].append(v)
    if perl:
        L += ["", "| Lead | mean SNR |", "|---|---|"] + [
            f"| {l} | {np.mean(perl[l]):.2f} dB |" for l in LEADS if l in perl
        ]
    err = [r for r in results if not r.get("ok")]
    if err:
        L += ["", "## Exceptions", ""] + [f"- {r['id']}-{r['type']}: {r.get('error')}" for r in err[:30]]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
