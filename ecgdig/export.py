"""Outputs of a reading in formats people use: CSV, JSON, WFDB, and pictures.

Used by the command line (`python -m ecgdig`) and by the web digitizer (`web/`). Every function takes
the dict returned by `ecgdig.digitize(...)` (with `return_debug=True` for the overlay picture) and
returns text, bytes or an image array; nothing here reads or writes files.
"""

from __future__ import annotations

import json

import cv2
import numpy as np

# keys of the result that are arrays or pictures, not metadata
_NOT_META = (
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

# the standard printout: three rows of four 2.5 s columns and a 10 s rhythm strip of II
PRINTOUT_ROWS = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"), ("II",))


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return str(v)


def to_csv(res: dict, decimals: int = 5) -> str:
    """Time in s and one column per lead in mV; an unread sample is an empty cell."""
    sig = np.asarray(res["signals"], float)
    t = np.arange(sig.shape[1]) / float(res["fs"])
    lines = ["t," + ",".join(res["leads"])]
    fmt = f"{{:.{decimals}f}}"
    for j in range(sig.shape[1]):
        row = [fmt.format(t[j])] + ["" if not np.isfinite(v) else fmt.format(v) for v in sig[:, j]]
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"


def metadata(res: dict) -> dict:
    """Everything but the arrays: layout, speed, gain, quality per lead, geometry."""
    return {k: v for k, v in res.items() if k not in _NOT_META}


def to_json(res: dict) -> str:
    return json.dumps(metadata(res), indent=2, ensure_ascii=False, default=_plain)


def to_wfdb(res: dict, record: str = "ecg", adc_gain: float = 1000.0) -> tuple[str, bytes]:
    """A WFDB record (header text and format-16 signal bytes): 1 unit = 1 µV, an unread sample is the
    WFDB missing value (-32768). Read with `wfdb.rdrecord(record)`."""
    sig = np.asarray(res["signals"], float)
    n_sig, n = sig.shape
    fs = float(res["fs"])
    d = np.round(sig * adc_gain)
    d = np.where(np.isfinite(d), np.clip(d, -32767, 32767), -32768).astype("<i2")
    data = d.T.tobytes()  # interleaved: sample 0 of every lead, then sample 1, ...
    head = [f"{record} {n_sig} {fs:g} {n}"]
    for k, name in enumerate(res["leads"]):
        col = d[k]
        first = int(col[0])
        checksum = int(col.astype(np.int64).sum()) & 0xFFFF
        checksum = checksum - 0x10000 if checksum >= 0x8000 else checksum
        head.append(f"{record}.dat 16 {adc_gain:g}(0)/mV 16 0 {first} {checksum} 0 {name}")
    head.append("# digitized by ecgdig (https://github.com/fmenegui/ecg-classic)")
    return "\n".join(head) + "\n", data


def render_printout(
    sig, leads=None, fs: float = 500.0, width: int = 2200, rows=PRINTOUT_ROWS, title: str = ""
) -> np.ndarray:
    """The signals redrawn as a standard printout (25 mm/s, 10 mm/mV) on a pink 1 mm / 5 mm grid:
    four rows of 2.5 s columns (the last one 10 s of II), an unread stretch left blank. BGR image."""
    leads = list(leads or ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"))
    sig = None if sig is None else np.asarray(sig, float)
    n_total = sig.shape[1] if sig is not None else int(10 * fs)
    margin = 20
    pxmm = (width - 2 * margin) / 250.0
    row_mm = 30.0
    height = int(round(len(rows) * row_mm * pxmm + 2 * margin))
    img = np.full((height, width, 3), 255, np.uint8)
    for i, x in enumerate(np.arange(margin, width - margin + 0.5, pxmm)):
        c = (160, 160, 240) if i % 5 == 0 else (215, 215, 252)
        cv2.line(img, (int(round(x)), margin), (int(round(x)), height - margin), c, 1)
    for i, y in enumerate(np.arange(margin, height - margin + 0.5, pxmm)):
        c = (160, 160, 240) if i % 5 == 0 else (215, 215, 252)
        cv2.line(img, (margin, int(round(y))), (width - margin, int(round(y))), c, 1)
    font = max(0.4, width / 2200 * 0.8)
    thick = max(1, int(round(width / 2200 * 1.5)))
    for r, names in enumerate(rows):
        top = margin + r * row_mm * pxmm
        base = top + 0.6 * row_mm * pxmm
        per = n_total // len(names)
        for c, name in enumerate(names):
            x0 = margin + c * (250.0 / len(names)) * pxmm
            cv2.putText(img, name, (int(x0) + 6, int(top + 0.22 * row_mm * pxmm)), cv2.FONT_HERSHEY_SIMPLEX, font,
                        (40, 40, 40), thick, cv2.LINE_AA)  # fmt: skip
            if sig is None or name not in leads:
                continue
            y = sig[leads.index(name), c * per : (c + 1) * per]
            fin = np.isfinite(y)
            if not fin.any():
                continue
            xs = x0 + np.arange(len(y)) / fs * 25.0 * pxmm
            ys = np.clip(base - y * 10.0 * pxmm, top + 2, top + row_mm * pxmm - 2)
            edges = np.flatnonzero(np.diff(np.r_[0, fin.astype(np.int8), 0]))
            for a, b in zip(edges[0::2], edges[1::2]):
                if b - a > 1:
                    pts = np.stack([xs[a:b], ys[a:b]], 1).round().astype(np.int32)
                    cv2.polylines(img, [pts], False, (20, 20, 20), thick, cv2.LINE_AA)
    if title:
        cv2.putText(img, title, (margin + 6, height - 6), cv2.FONT_HERSHEY_SIMPLEX, font * 0.8, (90, 90, 90), 1,
                    cv2.LINE_AA)  # fmt: skip
    return img


def png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("could not encode the picture")
    return buf.tobytes()


def jpg(img: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode the picture")
    return buf.tobytes()
