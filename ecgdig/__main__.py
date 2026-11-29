"""Command line:

python -m ecgdig image.jpg -o out               # writes out.csv, out.json, out_debug.jpg
python -m ecgdig image.jpg --layout 6x2 --speed 25 --gain 10
python -m ecgdig image.jpg --row-model row.onnx --page-model page.onnx   # hybrid reader
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from .digitize import LAYOUTS, Config, digitize


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="ecgdig", description="ECG image digitizer (classical; hybrid with --row-model/--page-model)"
    )
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default=None, help="prefix of the output files")
    ap.add_argument("--layout", default="auto", choices=["auto"] + list(LAYOUTS))
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--duration", type=float, default=None, help="s per row (default: measured)")
    ap.add_argument("--speed", type=float, default=None, help="mm/s (default: read on the page, else QRS/RR)")
    ap.add_argument("--gain", type=float, default=None, help="mm/mV (default: measured on the calibration pulse)")
    ap.add_argument("--ppmm", type=float, default=None, help="image px/mm, if known")
    ap.add_argument("--fill-limb", action="store_true", help="rebuild missing limb leads via Einthoven/Goldberger")
    ap.add_argument("--no-einthoven", action="store_true")
    ap.add_argument("--row-model", default="", help="row network ONNX (its .json sidecar gives the horizontal scale)")
    ap.add_argument("--page-model", default="", help="page-structure network ONNX")
    ap.add_argument(
        "--threads",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="threads for the per-segment fits (the result does not depend on it)",
    )
    a = ap.parse_args(argv)
    cfg = Config(
        fs=a.fs,
        duration=a.duration,
        speed=a.speed,
        gain=a.gain,
        layout=a.layout,
        einthoven=not a.no_einthoven,
        fill_limb=a.fill_limb,
        ppmm=a.ppmm,
        row_model=a.row_model,
        page_model=a.page_model,
        threads=a.threads,
    )
    res = digitize(a.image, cfg, return_debug=True)
    out = a.out or a.image.rsplit(".", 1)[0]
    sig = res["signals"]
    t = np.arange(sig.shape[1]) / res["fs"]
    hdr = "t," + ",".join(res["leads"])
    np.savetxt(out + ".csv", np.column_stack([t, sig.T]), delimiter=",", header=hdr, comments="", fmt="%.5f")
    debug_only = (
        "signals",
        "debug_image",
        "rectified",
        "ink",
        "bin",
        "jobs",
        "per_segment",
        "per_segment_weight",
        "internals",
    )
    meta = {k: v for k, v in res.items() if k not in debug_only}

    def _plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            return v.item()
        return str(v)

    with open(out + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=_plain)
    cv2.imwrite(out + "_debug.jpg", res["debug_image"])
    print(
        f"ok: {out}.csv  ({sig.shape[0]} leads x {sig.shape[1]} samples, layout {res['layout']}, "
        f"gain {res['gain_mm_per_mv']} mm/mV)"
    )


if __name__ == "__main__":
    sys.exit(main())
