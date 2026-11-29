"""Reference implementations: the versions of optimised functions as they were before the
optimisation (verbatim, from commit 705fa48), kept so tests/test_equivalence.py can check that the
optimised code gives exactly the same results."""

import numpy as np

from ecgdig.extract import OTHERS_NEARER, OTHERS_PEN, _bridge_table  # noqa: F401
from ecgdig.ocr import TH, _norm, _tvec, templates


def viterbi_track_reference(
    runs,
    base,
    R,
    w_base=0.004,
    c_gap=1.0,
    others=(),
    lw=None,
    w_edge=0.0,
    D=None,
    xa=0,
    bridge_ref=None,
    rigid=False,
    bridge_floor=0.0,
):
    """Pick one segment per column (or failure) minimizing a continuity cost.

    With D: a vertical jump between segments that the ink links (even weak, below the
    binarization threshold) costs little. The penalty is continuous: the QRS upstroke and
    downstroke, thin and light in a scan/photo, break apart in the binary map, and without
    this the tracker skipped the R peak or the S valley (the dominant error at the peaks)."""
    INF = 1e18
    n = len(runs)
    if n == 0:
        return []
    base, R = float(base), float(R)
    others = [float(o) for o in others]
    # Python scalars inside the loop (same values; NumPy scalars cost several times more)
    runs = [[(int(t), int(b), float(c), float(m)) for (t, b, c, m) in col] for col in runs]
    cs_br = None
    if D is not None and bridge_ref is not None and bridge_ref > 0 and n > 0:
        cs_br = _bridge_table(D, xa, n, R, bridge_floor)
        bridge_ref = float(bridge_ref - bridge_floor)
        Hb = cs_br.shape[0]
    states = []  # per column: list of (top, bot, center)
    backs = []
    flat_h = float(3.0 * (lw if lw else 0.3 * R))
    w_base, c_gap = float(w_base), float(c_gap)
    mx = [max(m for (_, _, _, m) in col) for col in runs if col]
    m_ref = float(np.median(mx)) if mx else 1.0

    _near = bool(OTHERS_NEARER[0])
    _pen = float(OTHERS_PEN[0])

    def emis(t, b, c, m):
        # distance from the interval to the baseline (0 if the segment crosses it)
        dm = max(0.0, t - base, base - b) / R
        # saturated prior: 2-4 mV waves are physiological; the penalty only needs to break
        # ties between nearby traces, not push a tall R back to the baseline
        e = min(w_base * dm * dm, 0.1)
        # flat stretch on top of ANOTHER lead's baseline = neighbouring trace.
        # (a tall R crosses the neighbouring row vertically: tall segment, no penalty)
        if others and (b - t) <= flat_h and (dm > 6 or _near):
            for ob in others:
                # (rows packed 3-8 mm apart: the neighbour's baseline is under 6 mm away; a
                # flat stretch nearer to it than to the own baseline is the neighbour's)
                if abs(c - ob) < 4 * R and (dm > 6 or abs(c - ob) < abs(c - base) - R):
                    e += 0.5 if dm > 6 else _pen
                    break
        if (b - t) / R > 30:
            e += 5.0
        if m < 0.35 * m_ref:  # weak fragment (halo/noise)
            e += 0.8
        return e

    _we = float(w_edge)
    _rigid = rigid

    def trans(pt, pb, pc, t, b, c, i=None):
        g = max(0.0, t - pb, pt - b) / R
        g0 = g
        if g > 0.2 and cs_br is not None and i is not None and i < cs_br.shape[1]:
            # empty vertical interval between the segments
            y0, y1 = (int(pb) + 1, int(t)) if t > pb else (int(b) + 1, int(pt))
            y0, y1 = max(0, y0), min(Hb, y1)
            if y1 > y0:
                # low quantile along the gap: a weak trace is continuous; scan stains/dots
                # have holes (the mean alone went through dark stains)
                ev = float(cs_br[y0:y1, i].min()) / bridge_ref
                if ev > 0.35:
                    g *= max(0.05, 1.0 - (ev - 0.35) / 0.35)
        # EDGE continuity: in a pen-drawn trace, from one column to the next at least one of
        # the edges (top/bottom) moves little; a letter stuck to the trace (label crossed by
        # an R) sits in the middle and breaks both
        # (steep trace: the whole segment translates from one column to the next, both edges
        # move together; only a stuck letter changes top and bottom unevenly)
        ed = min(abs(t - pt), abs(b - pb))
        if _rigid and g0 == 0.0:  # only with overlap: the same trace continuing
            ed = min(ed, abs((t - pt) - (b - pb)))
        return 2.0 * g + 0.5 * g * g + 0.02 * abs(c - pc) / R + _we * ed / R

    # arithmetic on Python scalars (float/int): same IEEE values, without the cost of NumPy
    # scalars in every sum
    prev_states = [(base, base, base)]
    prev_cost = [0.0]
    last_cost = prev_cost
    for i in range(n):
        col = runs[i]
        cs = []
        bk = []
        for t, b, c, m in col:
            best, arg = INF, -1
            k = 0
            for pt, pb, pc in prev_states:
                v = prev_cost[k] + trans(pt, pb, pc, t, b, c, i)
                if v < best:
                    best, arg = v, k
                k += 1
            cs.append(best + emis(t, b, c, m))
            bk.append(arg)
        # failure state (last index)
        pmin = min(prev_cost)
        kmin = prev_cost.index(pmin)  # first minimum, like np.argmin
        cs.append(pmin + c_gap)
        bk.append(kmin)
        new_states = [(t, b, c) for (t, b, c, m) in col]
        new_states.append(prev_states[kmin] if kmin < len(prev_states) else prev_states[-1])
        states.append(new_states)
        backs.append(bk)
        prev_states, prev_cost = new_states, cs
        last_cost = cs
    # backtrack
    sel = [None] * n
    k = last_cost.index(min(last_cost))
    for i in range(n - 1, -1, -1):
        is_gap = k == len(states[i]) - 1
        sel[i] = None if is_gap else k
        k = backs[i][k]
    return sel


def classify_word_reference(mask):
    """ocr.classify_word before Nov 28 (one _norm per width from the mask, one sum per template)."""
    import cv2

    ys, xs = np.nonzero(mask)
    if len(ys) < 6:
        return {}
    asp_c = (np.ptp(xs) + 1) / (np.ptp(ys) + 1)
    n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    big = [i for i in range(1, n_cc) if st_cc[i, cv2.CC_STAT_AREA] > 0.1 * len(ys)]
    if len(big) == 1 and asp_c < 0.42:
        fill = len(ys) / float((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
        if fill > 0.5:
            return {"I": float(min(1.0, 0.5 + fill / 2))}
    best = {}
    cache = {}
    for i, (_txt, canon, asp, _m) in enumerate(templates()):
        W = max(4, int(round(TH * asp)))
        if W not in cache:
            cache[W] = _norm(mask, W)
        a = cache[W]
        b = _tvec(i, W)
        if a is None or b is None:
            continue
        ncc = float((a * b).sum())
        pen = np.exp(-abs(np.log(asp_c / asp)) / 0.35)
        sc = max(0.0, ncc) * pen
        if sc > best.get(canon, 0.0):
            best[canon] = sc
    return best


def column_runs_reference(B, D, ya, yb, xa, xb):
    """extract.column_runs written as a plain loop over columns (its documented behaviour)."""
    out = []
    H = B.shape[0]
    for x in range(xa, xb):
        col = B[ya:yb, x]
        segs = []
        y = 0
        n = len(col)
        while y < n:
            if col[y]:
                a = y
                while y + 1 < n and col[y + 1]:
                    y += 1
                segs.append([a, y])
            y += 1
        merged = []
        for a, b in segs:  # fragments <= 3 px apart are one segment
            if merged and a - merged[-1][1] - 1 <= 3:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        colr = []
        for a, b in merged:
            d = D[ya + a : ya + b + 1, x].astype(np.float64)
            m = d.sum() + 1e-9
            yy = np.arange(ya + a, ya + b + 1, dtype=np.float64)
            colr.append((a + ya, b + ya, float((d * yy).sum() / m), float(m)))
        if len(colr) > 1:
            big = [c for c in colr if c[3] >= 0.6]
            colr = big or colr
        out.append(colr)
    assert H >= 0
    return out
