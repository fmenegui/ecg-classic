"""Opt-in recovery for curved paper and uncertain time origins.

The standard reader remains unchanged. Decisions here only see an image and
the digitizer's own diagnostics. No recording identifiers or labels.
"""

from __future__ import annotations

import dataclasses
import importlib
from contextlib import contextmanager

import numpy as np

from . import geometry, inkmodel
from .digitize import Config, digitize
from .lattice import needs_retry, neural_retry
from .layouts import LIBRARY


def eligible_clock(d, layout, chosen):
    return (
        chosen == "classical"
        and d["duration"] == 10
        and (d["pulses"] >= 2 or layout in ("6x2", "3x4"))
        and not needs_retry(d["grid_res_cell_mm"])
    )


def estimate_offsets(record, layout):
    """Pixel offsets per printed column for the default 10 px/mm and 500 Hz reader.

    Repeated right edges must agree. A pulse foot is weak evidence if the
    signal is attached to its falling edge. If there are true inter-column
    cuts, account for the leftover gap separately at each boundary.
    """
    if layout != record["layout"] or layout not in LIBRARY or record["rot"] != "None":
        return None
    n = record["n"]
    if n < 3 or abs(record["width"] - 2499.5) > 1:
        return None
    right = np.asarray(record["xe"])
    if len(right) < max(3, int(np.ceil(0.6 * n))):
        return None
    center = float(np.median(right))
    concordant = right[abs(right - center) <= 1.75]
    if len(concordant) < max(3, int(np.ceil(0.6 * n))):
        return None
    x = record["x"]
    end = float(np.median(concordant)) - x
    if abs(end) < 2 or abs(end) > 150:
        return None
    nc = len(LIBRARY[layout][0])
    cuts = record["cuts"] or []
    weak = np.asarray(record["weak"])
    tail = np.count_nonzero(abs(weak - x) < 3) >= 2
    if not cuts:
        if tail and 3 < end < 30:
            return [end] * nc
        if nc == 2 and layout == "6x2" and 3 < end < 20 and len(record["xl"]) >= 3:
            return [0.0, end]
        return None
    if len(cuts) != nc - 1 or nc < 2 or "+" in layout:
        return None
    first = 0.0
    if tail:
        if nc < 3:
            return None
        spacing = np.diff(cuts)
        if np.ptp(spacing) > 3:
            return None
        first = end - (nc - 1) * (float(np.median(spacing)) - 2500 / nc)
        if not 0 < first < 30:
            return None
    elif len(record["xl"]) < 2:
        return None
    if nc > 2 and abs(end - first) > 60:
        return None
    if nc == 2 and abs(end) > 25 and len(record["pulse"]) < 3:
        return None
    return list(np.linspace(first, end, nc))


def retime(signals, leads, layout, offsets):
    """Re-index a copy only. Preserve gaps. Never wrap a column into another."""
    shifted = signals.copy()
    if offsets is None:
        return shifted
    if signals.shape[1] != 5000:
        raise ValueError("Expected 10 seconds at 500 Hz")
    mapping = {}
    for row in LIBRARY[layout]:
        for col, lead in enumerate(row):
            name = lead.lstrip("-")
            off = offsets[col] if len(row) > 1 else offsets[0]
            if name in mapping and abs(mapping[name] - off) > 0.5:
                return signals.copy()
            mapping[name] = off
    for j, lead in enumerate(leads):
        delta = int(round(2 * mapping.get(lead, 0.0)))
        if not delta:
            continue
        shifted[j] = np.nan
        lo = max(0, -delta)
        hi = min(5000, 5000 - delta)
        shifted[j, lo:hi] = signals[j, lo + delta : hi + delta]
        # The ECG may contain a short lead and the same lead on a rhythm row.
        # Do not move short-lead values outside their printed interval.
        for row in LIBRARY[layout]:
            if len(row) == 1 and lead in row:
                break
        else:
            for row in LIBRARY[layout]:
                keys = [k.lstrip("-") for k in row]
                if lead in keys:
                    c = keys.index(lead)
                    shifted[j, : c * 5000 // len(row)] = np.nan
                    shifted[j, (c + 1) * 5000 // len(row) :] = np.nan
    return shifted


def utility(p):
    if p.get("reliability"):
        return p["reliability"]["score"]
    d = p["diag"]
    limb = d["parts"].get("limb") or 0.0
    score = float(p["quality"]["score"])
    score += 0.38 * limb + 0.1 * (d["pulses"] >= 3)
    if p["layout"] == "rows":
        score -= 1.0
    if d["duration_assumed"]:
        score -= 0.25
    return score


def choose(original, classic=None, net=None):
    """Select a corrected read only on evidence from grid, signal and layout."""
    if classic is None or not classic["diag"]["support"]:
        return "original"
    key = "classic"
    if net is not None and utility(net) > utility(classic):
        key = "net"
    candidate = net if key == "net" else classic
    before, after = classic["diag"]["support"]
    if candidate["layout"] == "rows":
        return "original"
    if before > 0.35 and after - before < 0.08:
        return "original"
    # A large improvement in carrier support is independent evidence for
    # rectification even if the previous score was high on a swapped layout.
    margin = 0.18 if after - before > 0.09 else 0.04
    return key if utility(candidate) + margin >= utility(original) else "original"


def compact(r):
    """The measurements used by the selector, with the same precision as eval_pm."""

    def num(x):
        return round(float(x), 3) if x is not None and np.isfinite(x) else None

    diag = dict(
        support=r.get("lattice_support"),
        duration=num(r.get("duration_s")),
        duration_assumed=r.get("duration_assumed"),
        grid_res_cell_mm=num(r.get("grid_residual_cell_mm")),
        pulses=r.get("pulses_found"),
        parts={
            k: num(v)
            for k, v in ((r.get("layout_info") or {}).get("parts") or {}).items()
            if isinstance(v, (float, int))
        },
        hscale=num(r.get("horizontal_scale")),
    )
    return dict(diag=diag, layout=r["layout"], quality=r["quality"], reliability=r.get("reliability"))


def clock_record(r):
    data = r["internals"]
    rad = data["rad"]
    span = (r["signals"].shape[1] - 1) / r["fs"] * 10 * r["speed_mm_per_s"] * r["horizontal_scale"]

    def vals(values):
        return np.round(values, 2).tolist()

    return dict(
        x=float(np.median(data["x0_rows"])),
        xl=vals(np.asarray(data["xl"]) + rad),
        xe=vals(np.asarray(data["xe"]) - rad - span),
        weak=vals(np.asarray(data["weak_edges"]) + rad),
        pulse=vals([p.get("x_fall", p["x_end"]) for p in data["pulses"] if p is not None]),
        cuts=data["column_cuts"],
        width=span,
        layout=r["layout"],
        n=len(data["rows"]),
        rot=r["rotation"],
    )


@contextmanager
def _settings():
    mod = importlib.import_module(".digitize", __package__)
    switches = [
        geometry.DENSE_GRID_RETRY,
        mod.PAIRED_PULSE_GAP,
        mod.ASSISTED_TIME_MARGIN,
        geometry.GRID_GRADIENT,
        mod.PAIRED_LEFT_ANCHOR,
    ]
    previous = [x[0] for x in switches]
    tile = inkmodel.ROW_TILE
    try:
        for switch, value in zip(switches, [True, True, True, False, False]):
            switch[0] = value
        yield
    finally:
        for switch, value in zip(switches, previous):
            switch[0] = value
        inkmodel.ROW_TILE = tile


def _read(image, cfg):
    r = digitize(image, cfg, return_debug=True)
    page = compact(r)
    r["time_record"] = clock_record(r)

    # Keep the printed intervals for the evaluator without retaining full debug arrays.
    def limits(segment):
        idx = np.flatnonzero(np.isfinite(segment))
        return [int(idx[0]), int(idx[-1])] if len(idx) else None

    r["segment_bounds"] = {name: [limits(v) for v in pieces] for name, pieces in r.get("per_segment", {}).items()}
    for key in ["debug_image", "rectified", "jobs", "ink", "bin", "internals", "per_segment", "per_segment_weight"]:
        r.pop(key, None)
    return r, page


def digitize_robust(image, *, row_model, page_model, expected_names=0):
    """Experimental CPU reader. Use one process per concurrent request.

    signals stays on the raw reconstruction clock. signals_timed is a
    separate estimate. Its gaps are NaN, including lost boundary samples.
    """
    cfg = Config(row_model=str(row_model), page_model=str(page_model), expected_names=expected_names)
    with _settings():
        r, p = _read(image, cfg)
        initial_selector = r.get("page_select")
        classic = net = None
        errors = []
        lattice_attempted = needs_retry(p["diag"]["grid_res_cell_mm"])
        if lattice_attempted:
            retry = dataclasses.replace(cfg, nonrigid="lattice", synth=False, page_select=False)
            try:
                rc, classic = _read(image, dataclasses.replace(retry, page_model="", row_model=""))
                d = classic["diag"]
                if neural_retry(classic["layout"], classic["quality"]["score"], d["parts"], d["hscale"], d["support"]):
                    inkmodel.ROW_TILE = 1024
                    rn, net = _read(image, retry)
            except (RuntimeError, ValueError, MemoryError) as exc:
                errors.append(str(exc))
        key = choose(p, classic, net)
        if key == "classic":
            r = rc
        if key == "net":
            r = rn
        off = None
        if key == "original" and eligible_clock(p["diag"], p["layout"], (r.get("page_select") or {}).get("chosen")):
            off = estimate_offsets(r["time_record"], r["layout"])
        r["signals_timed"] = retime(r["signals"], r["leads"], r["layout"], off)
        r["recovery"] = dict(chosen=key, offset_pixels=off, lattice_attempted=lattice_attempted, errors=errors)
        if expected_names:
            r["recovery"]["initial_selector"] = initial_selector
            r["recovery"]["candidates"] = {
                k: v["reliability"] for k, v in (("original", p), ("classic", classic), ("net", net)) if v
            }
        return r
