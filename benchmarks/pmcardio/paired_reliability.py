"""Paired reader evaluation using scoring artifacts only, without reference waveforms.

Example: python benchmarks/pmcardio/paired_reliability.py BASE_ZIPS NEW_ZIPS OUTPUT
Supply one scores-{part}.zip per scenario and optionally the archive metadata.csv.
"""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks import metrics
from benchmarks.pmcardio.eval_pm import LEADS
from benchmarks.pmcardio.full_recovery import HARD_PARTS

KEYS = ["scenario", "iid", "lead"]
COLS = ["snr", "pcc", "fail", "negative", "high", "risk", "complete", "good12", "matched", "rmse"]
SEED = 19627


def read_batch(path, model, part):
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read(model + ".json"))
    if (
        doc.get("part", part) != part
        or len(doc["rows"]) != 100
        or {row["image_id"] for row in doc["rows"]} != set(range(1, 101))
    ):
        raise ValueError(f"Missing or duplicate examinations in {path}")
    if len({r["scenario"] for r in doc["rows"]}) != 1:
        raise ValueError(f"Multiple scenarios in {path}")
    return doc


def read_trials(base, new, metadata=None, parts=HARD_PARTS):
    meta = {}
    if metadata is not None:
        info = pd.read_csv(metadata)
        for _, row in info.drop_duplicates("Image ID").iterrows():
            pages = int(row["ECG number of pages"])
            fmt = row["ECG format"].rstrip("R")
            exp = (
                fmt
                if pages == 1
                else "3x1-limb|3x1-aug|3x1-v13|3x1-v46"
                if pages == 4
                else "6x1-limb|6x1-prec"
                if fmt == "6x2"
                else "3x2-limb|3x2-prec"
            )
            meta[int(row["Image ID"])] = (5000 // int(row["ECG number of columns per page"]), exp)
    recs, manifest = [], []
    for part in parts:
        fn = f"scores-{part}.zip"
        for parent, model, label in [
            (base, "classical", "classic"),
            (base, "hybrid", "baseline"),
            (new, "hybrid", "reliable"),
        ]:
            path = parent / fn
            doc = read_batch(path, model, part)
            manifest.append(
                dict(
                    part=part,
                    reader=label,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    predictions=doc["sha256"],
                )
            )
            for r in doc["rows"]:
                ii = int(r["image_id"])
                n, expected = meta.get(ii, (np.nan, None))
                layout = "|".join(r["layout"])
                d = r.get("decisions", [])
                reads = [x["read"] for x in d]
                flags = sorted({f for a in reads for f in a["flags"]})
                powers = r["leads"]["_kaggle"]
                ratio = metrics.compute_snr(sum(v[0] for v in powers.values()), sum(v[1] for v in powers.values()))
                common = dict(
                    reader=label,
                    part=part,
                    scenario=r["scenario"],
                    iid=ii,
                    layout=layout,
                    matched=int(expected == layout) if expected is not None else np.nan,
                    linear=ratio,
                    score=min((a["score"] for a in reads), default=-5.0) if label == "reliable" else np.nan,
                    review=int(not reads or any(a["review"] for a in reads)) if label == "reliable" else np.nan,
                    reasons="|".join(flags) if d else "no_output" if label == "reliable" else "",
                    recovery="|".join(x["choice"] for x in d),
                    pulse=int(any(a["pulse"] is not None for a in reads)),
                    pale=int(any(a["grid_cleaned"] for a in reads)),
                    invalid=int(any(a["masked_spikes"] + a["invalid_pixels"] > 0 for a in reads)),
                    n_pages=len(r["layout"]),
                    n_segments=sum(a["segments"] for a in reads),
                    n_neural=sum(a["row_segments"] for a in reads),
                )
                for k in LEADS:
                    m = r["leads"][k]
                    missing = m is None
                    snr, pcc, rmse = (
                        (0.0, 0.0, np.sqrt(powers[k][0] / n)) if missing else (m["snr"], m["pcc"], m["rmse"])
                    )
                    recs.append(
                        dict(
                            **common,
                            lead=k,
                            energy=powers[k][0],
                            snr=snr,
                            pcc=pcc,
                            rmse=rmse,
                            fail=int(missing),
                            negative=int(snr < 0),
                            risk=int(missing or snr < 0),
                            high=int(snr >= 10 and pcc >= 0.90),
                        )
                    )
    a = pd.DataFrame(recs)
    if a.scenario.nunique() != len(parts) or a.duplicated(KEYS + ["reader"]).any() or a.groupby(KEYS).size().min() != 3:
        raise ValueError("Unpaired evaluation")
    if a.groupby(KEYS).energy.nunique().max() != 1:
        raise ValueError("Different reference energies")
    if not np.isfinite(a[["snr", "pcc", "fail"]]).all().all():
        raise ValueError("Invalid scores")
    g = a.groupby(["scenario", "iid", "reader"])
    a["complete"] = (g.fail.transform("sum") == 0).astype(int)
    a["good12"] = (g.high.transform("sum") == 12).astype(int)
    a["common"] = (a.groupby(KEYS).fail.transform("sum") == 0).astype(int)
    return a, pd.DataFrame(manifest)


def summarize(a, group):
    out = a.groupby(group)[COLS + ["linear"]].mean()
    out["n"] = a.groupby(group).size() // 12
    out["kaggle"] = 10 * np.log10(out.pop("linear").clip(lower=1e-12))
    return out.reset_index()


def paired(a, iterations=10000):
    stats = []
    for label, exclude in [("all", set()), ("outside_cases", {9, 17, 48, 65, 77})]:
        sub = a[~a.iid.isin(exclude)]
        by = sub.groupby(["reader", "iid"])[COLS + ["linear"]].mean()
        groups = by.loc["reliable"]
        ids = groups.index
        ix = np.random.default_rng(SEED).integers(0, len(ids), (iterations, len(ids)))
        for compare in ["baseline", "classic"]:
            baseline = by.loc[compare].loc[ids]
            for key in groups.columns:
                x, y = groups[key].to_numpy(), baseline[key].to_numpy()
                if not (np.isfinite(x).all() and np.isfinite(y).all()):
                    continue

                def score(z, key=key):
                    mean = z.mean(axis=-1)
                    return 10 * np.log10(np.maximum(1e-12, mean)) if key == "linear" else mean

                obs = score(x) - score(y)
                low, upper = np.percentile(score(x[ix]) - score(y[ix]), [2.5, 97.5])
                stats.append(
                    dict(
                        population=label,
                        control=compare,
                        n_ids=len(ids),
                        metric=key if key != "linear" else "kaggle",
                        prior=score(y),
                        new=score(x),
                        delta=obs,
                        lo=low,
                        hi=upper,
                    )
                )
    return pd.DataFrame(stats)


def curves(a):
    sub = a[a.reader == "reliable"]
    cases = summarize(sub, ["scenario", "iid", "score", "review"])
    selected = []

    def add(method, k, b):
        selected.append(
            dict(method=method, target=k, n=len(b), coverage=len(b) / len(cases), **b[COLS].mean().to_dict())
        )

    for frac in np.arange(1, 21) / 20:
        threshold = cases.score.nlargest(int(np.ceil(frac * len(cases)))).min()
        add("min_page_score", frac, cases[cases.score >= threshold])
    add("unflagged", np.nan, cases[cases.review == 0])
    add("flagged", np.nan, cases[cases.review == 1])
    return pd.DataFrame(selected)


def save(out, a, manifest, iterations=10000):
    out.mkdir(exist_ok=True, parents=True)
    trials = summarize(a, ["reader", "part", "scenario", "iid", "layout", "n_pages", "recovery", "reasons"])
    q = a[a.reader == "reliable"].drop_duplicates(["scenario", "iid"])
    cols = [
        "part",
        "iid",
        "score",
        "review",
        "reasons",
        "pulse",
        "pale",
        "invalid",
        "recovery",
        "n_neural",
        "n_segments",
    ]
    tables = dict(
        summary=summarize(a, ["reader"]),
        conditions=summarize(a, ["reader", "part", "scenario"]),
        leads=summarize(a, ["reader", "lead"]),
        cases=trials,
        decisions=q[cols],
        paired=paired(a, iterations),
        coverage=curves(a),
        hashes=manifest,
        detail=a[["reader", "part", "iid", "lead", "pcc", "snr", "rmse", "fail", "negative", "high", "risk", "common"]],
    )
    for name, frame in tables.items():
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
    print(tables["summary"].round(5).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--metadata", type=Path)
    args = ap.parse_args()
    save(args.out, *read_trials(args.base, args.new, args.metadata))
