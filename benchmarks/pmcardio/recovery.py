"""Run recovery on a PM-ECG-ID selection. Freeze every page before scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.pmcardio import eval_pm
from ecgdig.exam import digitize_exam


def groups(data, selection):
    """Use the page order but no layout, printed scale, lead names or reference signals."""
    names = pd.read_csv(selection).iloc[:, 0].tolist()
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected a nonempty selection of unique image paths")
    cols = ["Image relative path", "Image ID", "ECG ID", "Image page"]
    meta = pd.read_csv(data / "final_data/metadata.csv", usecols=cols)
    meta["scenario"] = meta["Image relative path"].str.split("/").str[0]
    wanted = set(names)
    exams = []
    for (scenario, iid, ecg), group in meta.groupby(["scenario", "Image ID", "ECG ID"]):
        paths = group.sort_values("Image page")["Image relative path"].tolist()
        if not wanted.intersection(paths):
            continue
        if not wanted.issuperset(paths) or group["Image page"].duplicated().any():
            raise ValueError(f"Expected all pages once for {scenario}/{iid}")
        wanted.difference_update(paths)
        exams.append(dict(scenario=scenario, image_id=int(iid), ecg=str(ecg), paths=paths))
    if wanted:
        raise ValueError(f"Unknown image paths: {sorted(wanted)[:3]}")
    return exams


def predict(data, exams, out, **options):
    """Save raw predictions and their segment windows, never the reference traces."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    manifest = []
    for i, exam in enumerate(exams):
        paths = [data / "visual_data" / p for p in exam["paths"]]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        try:
            readings = digitize_exam(paths, **options)
        except Exception as exc:  # noqa: BLE001  (a page the reader cannot read is a failure, as in eval_pm)
            print(f"failed {exam['scenario']}/{exam['image_id']}: {type(exc).__name__}: {exc}", flush=True)
            manifest.append(dict(**exam, pages=[dict(file=None, ok=False, err=str(exc)) for _ in paths]))
            continue
        saved = []
        for j, r in enumerate(readings):
            f = out / f"{i:05d}_{j}.npz"
            np.savez_compressed(
                f, signals=r["signals"].astype(np.float32), signals_timed=r["signals_timed"].astype(np.float32)
            )
            saved.append(
                dict(
                    file=f.name,
                    sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                    layout=r["layout"],
                    leads=r["leads"],
                    seg=r["segment_bounds"],
                    recovery=r["recovery"],
                    **({"diagnostics": r.get("reliability", {})} if options.get("reliable") else {}),
                )
            )
        manifest.append(dict(**exam, pages=saved))
        print(f"Read {i + 1}/{len(exams)}", flush=True)
    index = out / "predictions.json"
    index.write_text(json.dumps(dict(options=options, exams=manifest), default=str, indent=2))
    print("Predictions SHA-256", hashlib.sha256(index.read_bytes()).hexdigest(), flush=True)


def score(data, out):
    index = json.loads((out / "predictions.json").read_text())
    for exam in index["exams"]:
        for pg in exam["pages"]:
            if pg.get("file") is None:
                continue
            if hashlib.sha256((out / pg["file"]).read_bytes()).hexdigest() != pg["sha256"]:
                raise ValueError(f"Prediction changed: {pg['file']}")
    rows = []
    with np.load(data / "final_data/data/leads.npz") as cuts:
        for exam in index["exams"]:
            pages = []
            for pg in exam["pages"]:
                if pg.get("file") is None:
                    pages.append(dict(ok=False))
                    continue
                with np.load(out / pg["file"]) as z:
                    pages.append(dict(**pg, ok=True, signals=z["signals"]))
            # Lead cuts only. As in the reported PM90 experiment, do not score rhythm strips.
            per, _ = eval_pm.evaluate_ecg(cuts[exam["ecg"]], np.empty((0, 0)), pages)
            rows.append(
                dict(
                    scenario=exam["scenario"],
                    image_id=exam["image_id"],
                    ecg=exam["ecg"],
                    layout=[pg.get("layout") for pg in pages],
                    leads=per,
                    **(
                        {
                            "decisions": [
                                dict(read=pg["diagnostics"], choice=pg["recovery"]["chosen"]) for pg in exam["pages"]
                            ]
                        }
                        if index["options"].get("reliable")
                        else {}
                    ),
                )
            )
    (out / "results.json").write_text(json.dumps(dict(config=index["options"], rows=rows), default=float))
    return eval_pm.summarize(rows, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="Output of pmcardio/fetch.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", type=Path, help="Defaults to DATA/sel.csv")
    ap.add_argument("--row-model")
    ap.add_argument("--page-model")
    ap.add_argument("--independent", action="store_true", help="Skip the ordered multi-page retry")
    ap.add_argument("--rescore", action="store_true", help="Verify predictions.json page hashes and score only")
    a = ap.parse_args()
    if not a.rescore:
        if bool(a.row_model) != bool(a.page_model):
            ap.error("Use both model paths for hybrid, or neither for classical")
        cv2.setNumThreads(1)
        predict(
            a.data,
            groups(a.data, a.list or a.data / "sel.csv"),
            a.out,
            row_model=a.row_model,
            page_model=a.page_model,
            ordered=not a.independent,
        )
    score(a.data, a.out)


if __name__ == "__main__":
    main()
