"""Optional safeguards for a reader of one or more 12-lead sheets.

All evidence comes from the input page and the reader's own estimates.
"""

import math

import cv2
import numpy as np

from .layouts import LEAD_NAMES


def inside(y, height):
    return np.isfinite(y) & (y >= -0.5) & (y <= height - 0.5)


def suppress_spikes(s):
    """Mask isolated gross outliers before the limb projection. Do not clamp voltages."""
    rejected = []
    for a in s:
        valid = np.isfinite(a)
        bad = np.isinf(a)
        if valid.sum() >= 10:
            lo, center, hi = np.percentile(a[valid], [5, 50, 95])
            # A single-column reading must exceed both the absolute and relative guards.
            extreme = valid & (np.abs(a - center) > max(8.0, 10.0 * (hi - lo)))
            edges = np.diff(np.r_[False, extreme, False].astype(np.int8))
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                if end - start <= 4 or np.max(np.abs(a[start:end] - center)) > max(30.0, 30.0 * (hi - lo)):
                    bad[start:end] = True
        a[bad] = np.nan
        rejected.append(int(bad.sum()))
    return rejected


def pulse_evidence(rect, B, rows, ext, R):
    """Check repeated, aligned calibration rectangles independently of the row tracker.

    Require rise, plateau, fall and separated baseline legs. Measure the distance
    between horizontal stroke centres instead of subtracting an ECG stroke width.
    """
    from .extract import pulse_column

    if len(rows) < 3:
        return None
    spacing = float(np.median(np.diff(rows)))
    if spacing < 8 * R:
        return None
    left = [p[0] for p in ext if p is not None]
    if len(left) < 2:
        return None
    origin = float(np.median(left))
    width = min(B.shape[1], int(origin + 28 * R))
    if width < 10 * R:
        return None
    crop = rect[:, :width]
    # Use the lightest channel to separate the ink from a coloured grid.
    light = np.max(crop, axis=2)
    k = max(3, int(1.3 * R) | 1)
    enhanced = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    threshold = max(12.0, float(np.percentile(enhanced[::3, ::3], 98)) * 0.54)
    options = [B[:, :width], enhanced > threshold]
    # Validate both masks geometrically. A long grid line is not a pulse.
    for mask in options:
        col = pulse_column(mask, R)
        if not col:
            continue
        feet = np.array(col["feet"])
        a = int(round(col["x_start"]))
        b = int(round(col["x_end"]))
        if not (1.7 * R <= b - a <= 11.5 * R and origin - 20 * R <= a <= origin + 6 * R):
            continue
        if len(feet) < max(3, math.ceil(len(rows) * 0.55)):
            continue
        if abs(np.median(np.diff(feet)) - spacing) > 0.18 * spacing:
            continue
        if (np.min(abs(feet[:, None] - np.array(rows)[None, :]), axis=0) < 0.42 * spacing).sum() < max(
            3, len(rows) * 0.55
        ):
            continue
        ys = []
        accepted = []
        for bottom in feet:
            top = int(round(bottom - col["height"]))
            bottom = int(bottom)
            h = int(0.9 * R)
            if top < h or bottom + h >= len(light) or a < h:
                continue
            # The top of a rectangle must be dark and the interior mostly empty.
            l = a + (b - a) // 4
            r = b - (b - a) // 4
            plateau = mask[top - h : top + h + 1, l:r].mean(1)
            core = mask[top + h : bottom - h, l:r]
            if not core.size or plateau.max() < 0.7 or core.mean() > 0.38:
                continue
            legs = mask[bottom - h : bottom + h + 1, max(0, a - h) : a].mean(1)
            jt = np.flatnonzero(plateau >= 0.7)
            jb = np.flatnonzero(legs >= 0.5)
            if not len(jb) or not len(jt):
                continue
            height = bottom - top + np.median(jb) - np.median(jt)
            ys.append(height / R)
            accepted.append(dict(foot=bottom, top=top, mm=float(height / R)))
        if len(ys) < max(3, math.ceil(len(rows) * 0.5)):
            continue
        med = float(np.median(ys))
        value = min((2.5, 5.0, 10.0, 20.0, 40.0), key=lambda v: abs(med - v))
        if abs(med - value) < 0.12 * value and np.max(abs(np.array(ys) - med)) < 0.12 * value:
            return dict(gain=value, measured=med, votes=len(ys), x_start=a, x_end=b, observations=accepted)
    return None


def pale_ink(rect, pap, R):
    """Suppress a solid dark rectangular grid that dominates faint monochrome strokes."""
    # Only consider a repeated 5 mm grid, with bright nearly neutral paper.
    if R < 5 or min(rect.shape[:2]) < 50 * R:
        return None
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    if np.median(gray[::12, ::12]) < 235:
        return None
    d = (gray < 158) & (pap != 0)
    h, w = gray.shape

    def lines(a, extent):
        keep = np.flatnonzero(a > 0.34)
        if len(keep) < 7:
            return None
        groups = np.split(keep, np.where(np.diff(keep) > 1)[0] + 1)
        centers = np.array([np.median(g) for g in groups if len(g) < 0.65 * R])
        if len(centers) < max(7, extent / (14 * R)):
            return None
        if np.mean(np.abs(np.diff(centers) / R - 5) < 0.38) < 0.7:
            return None
        m = np.zeros(len(a), bool)
        for c in centers:
            i = int(round(c))
            m[max(0, i - int(0.28 * R)) : i + int(0.28 * R) + 1] = True
        return m

    xx = lines(d.mean(0), w)
    if xx is None:
        return None
    yy = lines(d.mean(1), h)
    if yy is None:
        return None
    domain = (~yy[:, None]) & (~xx[None, :]) & (pap != 0)
    if domain.mean() < 0.30 or d[domain].mean() > 0.002:
        return None
    # Reduce the contrast of isolated fine-grid dots. Retain
    # slanted strokes, interpolate only through the detected heavy rulings.
    gray = 255 - gray
    gray[~domain] = 0
    peak = float(np.percentile(gray[domain], 99.5))
    if not 9 < peak < 88:
        return None
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.75)
    threshold = max(3.0, 0.09 * peak)
    strength = np.clip((smooth.astype(np.float32) - threshold) * 210.0 / peak, 0, 255).astype(np.uint8)
    for axis, m in enumerate((yy, xx)):
        a = strength if axis == 0 else strength.T
        edges = np.diff(np.r_[False, m, False].astype(np.int8))
        for l, r in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if l == 0 or r == len(a):
                continue
            a[l:r] = np.linspace(a[l - 1].astype(float), a[r].astype(float), r - l + 2)[1:-1]
    return cv2.cvtColor(255 - strength, cv2.COLOR_GRAY2BGR)


def assess_reading(r, expected, pulse, spikes, jobs, pale=False, *, cuts=None):
    """Return a traceable decision score. Missing names and assumed time are evidence."""
    q = r.get("quality") or {}
    flags = []
    present = 0
    counts = list(spikes)
    used = 0
    for j in jobs:
        used += int(bool(j.get("model_used")))
    invalid = sum(int(j.get("invalid_px", 0)) for j in jobs)
    for ix, lead in enumerate(r["leads"]):
        info = q.get("leads", {}).get(lead, {})
        if lead not in LEAD_NAMES or "missing" in info.get("flags", []):
            continue
        finite = np.isfinite(r["signals"][ix])
        if finite.sum() < 0.3 * r["fs"]:
            continue
        present += 1
        if counts[ix]:
            info.setdefault("flags", []).append("isolated_outlier")
            info["masked_samples"] = counts[ix]
            info["score"] = 0.0
    cover = min(1.0, present / max(expected, 1))
    if cover < 1:
        flags.append("incomplete_names")
    if invalid or sum(counts):
        flags.append("invalid_samples")
    if r.get("duration_assumed"):
        flags.append("duration_assumed")
    scale = float(r.get("horizontal_scale") or 1.0)
    if not 0.93 <= scale <= 1.07:
        flags.append("clock_scale")
    # Check the ruler against the observed spacing between repeated column
    # boundaries. Independent of the starting point and the number of columns.
    layout_rows = r.get("layout_rows", [])
    nc = max(map(len, layout_rows), default=0)
    mismatch = None
    if nc >= 3 and cuts is not None and len(cuts) == nc - 1:
        intervals = np.diff(cuts)
        nominal = r["duration_s"] * r["speed_mm_per_s"] * r["px_per_mm"] * scale / nc
        if np.min(intervals) > 0 and np.ptp(intervals) < 0.12 * nominal:
            mismatch = float(abs(np.median(intervals) / nominal - 1))
            if mismatch > 0.055:
                flags.append("column_spacing")
    quality = float(q.get("score") or 0.0)
    if quality < 0.40:
        flags.append("low_quality")
    limb = ((r.get("layout_info") or {}).get("parts") or {}).get("limb") or 0.0
    if not np.isfinite(limb):
        limb = 0.0
    # Bound the influence of a closure score computed before the final curve.
    terms = dict(
        quality=quality * cover,
        coverage=-0.82 * (1.0 - cover),
        limb=0.40 * float(np.clip(limb, -1, 1)),
        duration=-0.20 * int(bool(r.get("duration_assumed"))),
        scale=-min(0.50, 2.5 * abs(math.log(max(scale, 0.01)))),
        spacing=-min(0.45, 3.0 * max((mismatch or 0.0) - 0.02, 0.0)),
        spikes=-0.50 * int(sum(counts) > 0 or invalid > 0),
    )
    suspicious = sum(1 for row in q.get("leads", {}).values() if "suspect" in row.get("flags", []))
    if suspicious > expected / 3:
        flags.append("many_suspect_leads")
    if not q.get("leads"):
        flags.append("quality_unavailable")
    if r.get("gain_mm_per_mv") in (2.5, 40.0) and pulse is None:
        flags.append("unverified_gain")
    if r.get("layout") in ("free", "rows") or present == 0:
        flags.append("unassigned")
    return dict(
        score=float(sum(terms.values())),
        terms=terms,
        flags=flags,
        review=bool(flags),
        named=present,
        expected=expected,
        duration=r.get("duration_s"),
        scale=scale,
        gain=r.get("gain_mm_per_mv"),
        pulse=pulse,
        column_error=mismatch,
        row_segments=used,
        segments=len(jobs),
        masked_spikes=sum(counts),
        invalid_pixels=invalid,
        grid_cleaned=bool(pale),
    )


def page_score(r):
    return r["reliability"]["score"]


def evidence(r):
    if r is None:
        return None
    return dict(layout=r.get("layout"), **r.get("reliability", {}))


def pulse_rows(rows, left, right, levels, source, width, stroke, R):
    """Geometric evidence on each row, including rejected candidates. Units are rectified pixels and mm."""

    def info(p, mirrored):
        if p is None:
            return None
        a, b = float(p["x_start"]), float(p["x_end"])
        foot = float(p["foot"])
        top = float(p["top"])
        if mirrored:
            a, b = width - 1 - b, width - 1 - a
        return dict(
            x_start=a,
            x_end=b,
            top=top,
            foot=foot,
            height_mm=(foot - top + 1 - float(stroke)) / R,
            half=bool(p.get("half")),
            step=bool(p.get("step")),
        )

    return [
        dict(
            row=i,
            baseline=float(y),
            left=info(l, False),
            right=info(r, True),
            source=side,
            primary_mm_mv=float(g1),
            second_mm_mv=float(g2) if g2 is not None else None,
        )
        for i, (y, l, r, (g1, g2), side) in enumerate(zip(rows, left, right, levels, source, strict=True))
    ]


def disagreement(a, b):
    """Describe conflicts without changing the reader score or the chosen signal."""
    if a is None or b is None:
        return dict(single_candidate=True, both_flagged=False)
    x, y = a["reliability"], b["reliability"]
    return dict(
        single_candidate=False,
        both_flagged=x["review"] and y["review"],
        gain_disagrees=x["gain"] != y["gain"],
        duration_disagrees=x["duration"] != y["duration"],
        layout_disagrees=a["layout"] != b["layout"],
        scale_difference=abs(x["scale"] - y["scale"]),
    )
