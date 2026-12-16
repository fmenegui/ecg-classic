"""One PM-ECG-ID scenario per worker. Publish metrics only, never ECGs or images."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.pmcardio import eval_pm, recovery

URLS = (
    "https://zenodo.org/api/records/13617673/files/pmcardio_ecg_image_database.zip/content",
    "https://zenodo.org/records/13617673/files/pmcardio_ecg_image_database.zip?download=1",
)
# ZIP64 central directory of the pinned Zenodo version. Ranges use exclusive ends.
OFFSET, END = 33862928609, 33863935685
INDEX = "1fa1406497d6363ae82e8abd82165610499af30582c870679f25657fa9e8d1ab"
META = "6d89d1990692767eef15560737e2c0ebce517a22b4da7068a2bcd68ae231daea"
CUTS = "0b2046c21b4dfdc90dcef5a023504af294769c0555adbbb1810ecf359a7c4be5"
MODES = {
    "hybrid": dict(ordered=True, row_model="models/row.onnx", page_model="models/page_best.onnx"),
    "classical": dict(ordered=False),
}


HARD_PARTS = (49, 45, 48, 39, 42, 35, 26, 40, 33, 25, 37, 32, 27, 11, 15, 9, 8, 2, 4)
RELIABLE = os.environ.get("PM_RELIABLE") == "1"
if RELIABLE:
    MODES = {"hybrid": dict(**MODES["hybrid"], reliable=True)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def block(start, stop):
    size = stop - start
    for k in range(9):
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "180",
                "--max-filesize",
                str(size),
                "-r",
                f"{start}-{stop - 1}",
                URLS[k % 2],
            ],
            stdout=subprocess.PIPE,
        )
        if not r.returncode and len(r.stdout) == size:
            return r.stdout
        time.sleep(min(120, 3 * (2**k)))
    raise OSError(f"Missing ZIP bytes {start}:{stop}")


def fill(handle, entries):
    """Write a contiguous range into a sparse file. The ZIP reader verifies each CRC."""
    start = min(i.header_offset for i in entries)
    stop = min(OFFSET, max(i.header_offset + i.compress_size + 512 for i in entries))
    step = 16 * 1024**2
    handle.seek(start)
    for pos in range(start, stop, step):
        handle.write(block(pos, min(stop, pos + step)))
    handle.flush()


def checked(data, sha):
    if digest(data) != sha:
        raise ValueError("PM-ECG-ID archive checksum mismatch")
    return data


def fetch(root, part, *, labels=False):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "archive.partial").open("wb+") as f:
        f.seek(OFFSET)
        f.write(checked(block(OFFSET, END), INDEX))
        f.flush()
        with zipfile.ZipFile(f) as z:
            if labels:
                entry = z.getinfo("final_data/data/leads.npz")
                fill(f, [entry])
                dst = root / entry.filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(checked(z.read(entry), CUTS))
                return
            entry = z.getinfo("final_data/metadata.csv")
            fill(f, [entry])
            dst = root / entry.filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(checked(z.read(entry), META))
            paths = pd.read_csv(dst)["Image relative path"]
            scenarios = paths.str.split("/").str[0]
            names = sorted(scenarios.unique())
            if len(names) != 60 or not 0 <= part < 60:
                raise ValueError("Expected 60 scenarios")
            scenario = names[part]
            sel = paths[scenarios == scenario]
            if len(sel) != 110 or not sel.is_unique:
                raise ValueError("Expected 110 pages per scenario")
            sel.to_csv(root / "sel.csv", index=False)
            exams = recovery.groups(root, root / "sel.csv")
            validate(exams, 1)
            print(f"Scenario {part} {scenario} with {len(exams)} exams", flush=True)
            entries = [z.getinfo("final_data/visual_data/" + name) for name in sel]
            fill(f, entries)
            for name, item in zip(sel, entries):
                image = root / "visual_data" / name
                image.parent.mkdir(exist_ok=True, parents=True)
                image.write_bytes(z.read(item))
            return exams


def validate(rows, count):
    scenarios = {x["scenario"] for x in rows}
    keys = {(x["scenario"], x["image_id"]) for x in rows}
    if (
        len(scenarios) != count
        or len(rows) != 100 * count
        or keys != {(sc, i) for sc in scenarios for i in range(1, 101)}
    ):
        raise ValueError("Missing or duplicate scenario and image ID pairs")


def worker(root, mode, start):
    cv2.setNumThreads(1)
    exams = json.loads((root / "exams.json").read_text())
    for idx in range(start, len(exams)):
        dest = root / mode / str(idx)
        if dest.exists():
            shutil.rmtree(dest)
        print(f"{mode} exam {idx + 1}/{len(exams)}", flush=True)
        recovery.predict(root, [exams[idx]], dest, **MODES[mode])


def predict_all(root, mode, exams):
    """Use a fresh process after a reader error. Count repeat failures as twelve missing leads."""
    out = root / mode
    out.mkdir(parents=True, exist_ok=True)
    records, errors = [], []
    while len(records) < len(exams):
        start = len(records)
        command = [sys.executable, __file__, "worker", str(root), mode, str(start)]
        result = subprocess.run(command)
        for idx in range(start, len(exams)):
            marker = out / str(idx) / "predictions.json"
            if not marker.is_file():
                break
            rec = json.loads(marker.read_text())["exams"][0]
            if rec["paths"] != exams[idx]["paths"] or len(rec["pages"]) != len(rec["paths"]):
                raise ValueError("Mismatched prediction")
            for pg in rec["pages"]:
                pg["file"] = f"{idx}/" + pg["file"]
            records.append(rec)
        if len(records) == start:
            if not result.returncode:
                raise RuntimeError("Reader failed to write predictions")
            if start in errors:
                records.append(dict(**exams[start], pages=[]))
            else:
                errors.append(start)
            if len(errors) >= 5 and not any(x["pages"] for x in records):
                raise RuntimeError("Reader failed on every exam")
    manifest = out / "predictions.json"
    manifest.write_text(json.dumps(dict(options=MODES[mode], exams=records)))
    print(mode, "frozen", digest(manifest.read_bytes()), "unread", sum(not x["pages"] for x in records), flush=True)


def parallel_predict(root, mode, exams):
    """Two independent reader processes. Join the manifests before opening any labels."""

    def subset(n):
        split = root / f"split{n}"
        split.mkdir(exist_ok=True)
        (split / "visual_data").symlink_to((root / "visual_data").resolve(), target_is_directory=True)
        batch = exams[n::2]
        (split / "exams.json").write_text(json.dumps(batch))
        predict_all(split, mode, batch)
        predictions = split / mode
        items = json.loads((predictions / "predictions.json").read_text())["exams"]
        for rec in items:
            for page in rec["pages"]:
                page["file"] = f"split{n}/" + page["file"]
        return items

    with ThreadPoolExecutor(max_workers=2) as pool:
        pieces = list(pool.map(subset, range(2)))
    out = root / mode
    out.mkdir(exist_ok=True)
    for n in range(2):
        (root / f"split{n}" / mode).rename(out / f"split{n}")
    records = [pieces[i % 2][i // 2] for i in range(len(exams))]
    if [r["paths"] for r in records] != [r["paths"] for r in exams]:
        raise ValueError("Invalid merge order")
    index = out / "predictions.json"
    index.write_text(json.dumps(dict(options=MODES[mode], exams=records)))
    print(mode, "frozen", digest(index.read_bytes()), flush=True)


def run(part, root, report):
    if RELIABLE and part not in HARD_PARTS:
        raise ValueError("Unexpected challenge scenario")
    exams = fetch(root, part)
    (root / "exams.json").write_text(json.dumps(exams))
    for mode in MODES:
        (parallel_predict if RELIABLE else predict_all)(root, mode, exams)
    fetch(root, part, labels=True)
    for mode in MODES:
        out = root / mode
        recovery.score(root, out)
        rows = json.loads((out / "results.json").read_text())["rows"]
        validate(rows, 1)
        for row in rows:
            row.pop("ecg")
        report.mkdir(exist_ok=True, parents=True)
        (report / f"{mode}.json").write_text(
            json.dumps(dict(rows=rows, part=part, sha256=digest((out / "predictions.json").read_bytes())))
        )


def merge(src, dest):
    for mode in MODES:
        parts = [json.loads(f.read_text()) for f in sorted(src.glob(f"*/{mode}.json"))]
        rows = [r for p in parts for r in p["rows"]]
        expected = len(HARD_PARTS) if RELIABLE else 60
        validate(rows, expected)
        if RELIABLE and {p["part"] for p in parts} != set(HARD_PARTS):
            raise ValueError("Missing hard scenario")
        if len(parts) != expected or any(set(eval_pm.LEADS).difference(r["leads"]) for r in rows):
            raise ValueError("Incomplete lead or scenario coverage")
        out = dest / mode
        out.mkdir(exist_ok=True, parents=True)
        (out / "results.json").write_text(json.dumps(dict(config=MODES[mode], rows=rows)))
        print(mode, "unread exams", sum(not r["layout"] for r in rows))
        eval_pm.summarize(rows, out)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
                print(f"## {mode} recovery\n", (out / "summary.md").read_text(), sep="\n", file=summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("worker", "run", "merge"))
    ap.add_argument("root", type=Path)
    ap.add_argument("arg")
    ap.add_argument("position", type=int, nargs="?")
    a = ap.parse_args()
    if a.action == "worker":
        worker(a.root, a.arg, a.position)
    elif a.action == "merge":
        merge(a.root, Path(a.arg))
    else:
        run(int(a.arg), a.root, Path("report"))
