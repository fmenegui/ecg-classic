"""Unit tests of the reader's helpers (ecgdig/digitize.py) on hand-built binary pages: column gaps,
label gaps, repeated pulses, off-rhythm rows, leading pulses, the separator mark, the Einthoven
projection and the error paths of the two-reading choices."""

import importlib

import cv2
import numpy as np
import pytest

from ecgdig import Config, digitize

dg = importlib.import_module("ecgdig.digitize")
R = 10.0


def trace_row(B, y, x0, x1, beats_px=80, amp=25, phase=0):
    """A wiggly 2 px trace from x0 to x1 at baseline y, with a QRS spike every beats_px."""
    xs = np.arange(x0, x1)
    ys = y + 2 * np.sin(xs / 9.0)
    k = (xs + phase) % beats_px
    ys = ys - amp * np.exp(-0.5 * ((k - beats_px / 2) / 2.0) ** 2)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    img = np.zeros(B.shape, np.uint8)
    cv2.polylines(img, [pts], False, 1, 2)
    B |= img > 0


def pulse(B, x, foot, w=50, h=100):
    pts = np.array(
        [(x - 20, foot), (x, foot), (x, foot - h), (x + w, foot - h), (x + w, foot), (x + w + 20, foot)], np.int32
    )
    img = np.zeros(B.shape, np.uint8)
    cv2.polylines(img, [pts], False, 1, 2)
    B |= img > 0


ROWS = [150, 300, 450]
HALF = 60


def columns_page(gap=40, k=4, width=600, L=200, labels=False, pulses=False):
    B = np.zeros((600, L + k * width + (k - 1) * gap + 200), bool)
    for y in ROWS:
        for c in range(k):
            a = L + c * (width + gap)
            trace_row(B, y, a + (80 if pulses and c else 0), a + width, phase=13 * c)
            if pulses and c:
                pulse(B, a + 10, y)
            if labels and c:
                # a lead label in the gap before the column, touching nothing
                cv2.putText(B.view(np.uint8), "V", (a - gap + 8, y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, 2)
    return B


def extents(B):
    from ecgdig.extract import row_extent

    return [row_extent(B, y, HALF, R) for y in ROWS]


def test_column_gaps_found():
    B = columns_page()
    g = dg._column_gaps(B, ROWS, extents(B), HALF, R)
    assert g is not None and len(g) == 3
    for (a, b), c in zip(g, (1, 2, 3)):
        assert abs(a - (200 + c * 640 - 40)) <= 3 and abs(b - (200 + c * 640)) <= 3


def test_column_gaps_with_labels():
    B = columns_page(labels=True)
    g = dg._column_gaps(B, ROWS, extents(B), HALF, R)
    assert g is not None and len(g) == 3


def test_column_gaps_rejects_unequal_and_short():
    B = np.zeros((600, 2600), bool)
    for y in ROWS:
        trace_row(B, y, 200, 900)
        trace_row(B, y, 940, 2400)  # 70 mm and 146 mm: not equal columns
    assert dg._column_gaps(B, ROWS, extents(B), HALF, R) is None
    assert dg._column_gaps(B, ROWS[:1], extents(B)[:1], HALF, R) is None
    Bs = np.zeros((600, 600), bool)
    for y in ROWS:
        trace_row(Bs, y, 50, 500)
    assert dg._column_gaps(Bs, ROWS, extents(Bs), HALF, R) is None  # < 60 mm of trace


def test_label_gaps_sliver():
    """A label joined to the next column leaves only a thin blank sliver at the boundary."""
    B = columns_page(gap=40)
    for y in ROWS:
        for c in (1, 2, 3):
            a = 200 + c * 640
            B[y - 20 : y + 5, a - 36 : a + 1] = True  # the label fills the gap but 4 px
    assert dg._column_gaps(B, ROWS, extents(B), HALF, R) is None
    g = dg._label_gaps(B, ROWS, extents(B), HALF, R)
    assert g is None or len(g) == 3


def test_mid_pulse_cuts():
    B = columns_page(gap=0, pulses=True)
    cuts = dg._mid_pulse_cuts(B, ROWS, extents(B), HALF, R)
    if cuts is not None:
        assert 1 <= len(cuts) <= 3
        for a, b in cuts:
            assert b > a


def test_shift_pulse_and_trace_span():
    keep = np.ones(100, bool)
    keep[10:20] = False
    q = dg._shift_pulse(dict(x_start=30, x_end=40.0, x_fall=None, foot=5), keep)
    assert q["x_start"] == 20 and q["x_end"] == 30.0 and q["x_fall"] is None and q["foot"] == 5
    assert dg._trace_span([(10, 100), (12, 98), (30, 90), (11, 101)]) == (10, 100)


def test_beat_coherence_drops_off_rhythm_edge_row():
    rows = np.array([100, 250, 400, 550, 860])
    B = np.zeros((950, 3000), bool)
    for y in rows[:4]:
        trace_row(B, y, 100, 2900, beats_px=90, amp=40)
    trace_row(B, 860, 100, 2900, beats_px=270, phase=46, amp=40)  # beats between the others, off the row step
    ext = [(100, 2900)] * len(rows)
    keep = dg._beat_coherence_drop(B, rows, ext, 60, R)
    assert keep[:4].all() and not keep[4]
    assert dg._beat_coherence_drop(B, rows[:3], ext[:3], 60, R).all()  # < 4 rows: nothing dropped


def test_beat_xs_and_excursions():
    B = np.zeros((300, 2000), bool)
    trace_row(B, 150, 100, 1900, beats_px=100, amp=40)
    xs = dg._beat_xs(B, 150, 80, R)
    assert 15 <= len(xs) <= 19 and np.all(np.diff(xs) > 50)
    assert dg._excursions(B, 150, 80, R) >= 15
    assert len(dg._beat_xs(np.zeros((300, 2000), bool), 150, 80, R)) == 0


def test_pick_rows_and_corr():
    assert dg._pick_rows([10, 20, 30], {10: 1, 20: 2, 30: 3}, 5) == [10, 20, 30]
    assert dg._pick_rows([10, 20, 30, 40], {10: 1, 20: 9, 30: 3, 40: 8}, 2) == [20, 40]
    t = np.linspace(0, 10, 2000)
    a = np.sin(2 * np.pi * 1.2 * t)
    assert dg._corr(a, a) > 0.99
    b = a.copy()
    b[:1990] = np.nan
    assert dg._corr(a, b) == 0.0
    assert dg._corr(np.ones(500), a[:500]) == 0.0


def test_cut_leading_pulse():
    fs = 500
    v = np.zeros(2000)
    v[:60] = 1.0  # a 1 mV plateau for 120 ms at the start, then the trace
    v[60:] = 0.1 * np.sin(np.arange(1940) / 20)
    out = dg._cut_leading_pulse(v.copy(), fs)
    assert np.isnan(out[:60]).all() and np.isfinite(out[80:]).all()
    assert np.array_equal(dg._cut_leading_pulse(v[:20].copy(), fs), v[:20])
    assert np.isnan(dg._cut_leading_pulse(np.full(500, np.nan), fs)).all()


def test_tick_span_and_edge_stroke():
    xs = np.arange(100, 140).astype(float)
    top = np.full(40, 50.0)
    bot = np.full(40, 52.0)
    top[18:21] = 40.0
    bot[18:21] = 65.0  # the separator mark: 3 columns, 2.5 mm tall
    span = dg._tick_span(xs, top, bot, 119.0, R)
    assert span == (118.0, 120.0)
    assert dg._tick_span(xs, np.full(40, 50.0), np.full(40, 52.0), 119.0, R) is None
    assert dg._tick_span(np.zeros(0), top, bot, 119.0, R) is None
    # a falling QRS stroke running into the boundary
    bot2 = np.full(40, 52.0)
    bot2[20:30] = 52.0 + 4.0 * np.arange(1, 11)
    bot2[30:] = 60.0
    x, y = dg._edge_stroke(xs, top.copy(), bot2, 119.0, 135.0, 1.0, R, "end")
    assert len(x) >= 2 and np.all(np.diff(y) > 0)
    x, y = dg._edge_stroke(np.zeros(0), top, bot, 0, 1, 1.0, R, "start")
    assert len(x) == 0


def test_drops_rhythm():
    assert dg._drops_rhythm("3x4+1", "3x4")
    assert dg._drops_rhythm("3x4+3", "3x4+1")
    assert not dg._drops_rhythm("3x4", "3x4+1")
    assert not dg._drops_rhythm("6x2", "3x4")
    assert not dg._drops_rhythm(None, "3x4")


def test_einthoven_fuse_projection_and_fill():
    rng = np.random.default_rng(0)
    I, II = rng.normal(size=(2, 300))
    s = np.full((12, 300), np.nan, np.float32)
    s[0], s[1] = I, II
    s[2] = II - I + 0.1  # III off by 0.1 mV
    nm = np.ones((12, 300), np.float32)
    out = dg.einthoven_fuse(s, nm)
    np.testing.assert_allclose(out[0] - out[1] + out[2], 0, atol=1e-5)
    full = dg.einthoven_fuse(s, nm, fill=True)
    np.testing.assert_allclose(full[3], -(full[0] + full[1]) / 2, atol=1e-5)
    np.testing.assert_allclose(full[5], full[1] - full[0] / 2, atol=1e-5)
    # only aVR and aVL: I, II, III rebuilt from them
    t = np.full((12, 300), np.nan, np.float32)
    t[3], t[4] = -(I + II) / 2, I - II / 2
    f2 = dg.einthoven_fuse(t, nm, fill=True)
    np.testing.assert_allclose(f2[0], I, atol=1e-4)
    np.testing.assert_allclose(f2[1], II, atol=1e-4)


def test_baseline_guard_and_reading_score():
    fs = 500
    sig = np.zeros((12, 5000), np.float32)
    sig[0, 1000:1100] = 4.0  # a 4 mV step: the trace jumped rows
    g = dg._baseline_guard(sig.copy(), fs)
    assert g.shape == sig.shape
    assert dg._reading_score(dict(quality=dict(score=0.5), layout_info=None)) == pytest.approx(
        dg._reading_score(dict(quality=dict(score=0.5)))
    )


def test_row_model_meta(tmp_path):
    import json

    m = tmp_path / "row.onnx"
    m.write_bytes(b"")
    assert dg._row_model_meta(str(m)) == {}
    (tmp_path / "meta.json").write_text(json.dumps({"xup": 3}))
    assert dg._row_model_meta(str(m))["xup"] == 3
    (tmp_path / "row.json").write_text("not json")
    assert dg._row_model_meta(str(m)) == {}
    (tmp_path / "row.json").write_text(json.dumps([1, 2]))
    assert dg._row_model_meta(str(m)) == {}
    (tmp_path / "row.json").write_text(json.dumps({"xup": 2}))
    assert dg._resolve_row_xup(Config(row_model=str(m))).row_xup == 2
    assert dg._resolve_row_xup(Config(row_model=str(m), row_xup=4)).row_xup == 4
    assert dg._resolve_row_xup(Config()).row_xup == 1


@pytest.fixture(scope="module")
def page():
    from ecgdig.synth import render, synth_signals

    rng = np.random.default_rng(3)
    img, _, _ = render(synth_signals(rng), rng, ppmm=6.0, degrade="none")
    return img


def test_broken_network_falls_back(page, tmp_path):
    """A network that cannot be loaded never brings the reading down: the classical one is kept
    and the error is reported."""
    bad = str(tmp_path / "missing.onnx")
    r = digitize(page, Config(ink_model=bad))
    assert r["hybrid"]["chosen"] == "classical" and r["hybrid"]["errors"]
    r = digitize(page, Config(page_model=bad))
    assert r["page_select"]["chosen"] == "classical" and r["page_select"]["errors"]
    r = digitize(page, Config(dewarp_model=bad))
    assert r["dewarp_select"]["chosen"] == "photo" and r["dewarp_select"]["errors"]


def test_both_readings_fail_raise(tmp_path, monkeypatch):
    bad = str(tmp_path / "missing.onnx")

    def boom(*a, **k):
        raise RuntimeError("no page")

    monkeypatch.setattr(dg, "_digitize_once", boom)
    for kw in (dict(ink_model=bad), dict(page_model=bad), dict(dewarp_model=bad)):
        with pytest.raises(RuntimeError):
            digitize(np.full((80, 80, 3), 255, np.uint8), Config(photo_norm=False, **kw))


def test_paired_pulse_origin():
    rows = [150, 350, 550]
    B = np.zeros((700, 1650), bool)
    for y in rows:
        for x in (50, 850):
            pulse(B, x + 21, y)
            B[y, x + 100 : x + 700] = True
    ext = [(50, 1549)] * 3
    gaps = dg._column_gaps(B, rows, ext, 110, R)
    assert gaps == [(750, 850)]
    assert dg._paired_pulse_gap(B, rows, ext, 110, R, gaps) == [(750, 950)]
    # An attached waveform, a missing pulse or unequal widths must not lose samples.
    assert dg._paired_pulse_gap(B, rows, [(50, 1500)] * 3, 110, R, gaps) == gaps
    B[150, 940:951] = True
    assert dg._paired_pulse_gap(B, rows, ext, 110, R, gaps) == gaps
    B[:250, 850:950] = False
    assert dg._paired_pulse_gap(B, rows, ext, 110, R, gaps) == gaps


@pytest.mark.parametrize(
    "enabled,layout,assumed,seconds,chosen",
    [
        (False, "6x2", False, 12, "classical"),
        (True, "6x2", False, 12, "network"),
        (True, "auto", False, 12, "classical"),
        (True, "6x2", True, 12, "classical"),
        (True, "6x2", False, 10, "classical"),
    ],
)
def test_assisted_time_margin(monkeypatch, enabled, layout, assumed, seconds, chosen):
    def read(img, cfg, debug):
        if cfg.page_model:
            return dict(layout="6x2", duration_s=seconds, duration_assumed=assumed, score=0.9752)
        return dict(layout="6x2", duration_s=10, duration_assumed=True, score=0.9716)

    monkeypatch.setattr(dg, "ASSISTED_TIME_MARGIN", [enabled])
    monkeypatch.setattr(dg, "_digitize_once", read)
    monkeypatch.setattr(dg, "_reading_score", lambda r: r["score"])
    cfg = Config(layout=layout, page_model="dummy", photo_norm=False, orient_check=False)
    result = digitize(np.zeros((80, 80, 3), np.uint8), cfg)
    assert result["page_select"]["chosen"] == chosen


def test_paired_left_anchor():
    # Moving the right edge after a paired pulse cut should not move time zero.
    xl = [198.0, 197.5, 198.0]
    xe = [2705.0] * 3
    ends = dg._paired_end_votes(xl, xe, 10, True)
    assert dg._vote_x0(xl, ends, 2, 2499.5, 10) == 200
    assert dg._paired_end_votes(xl, xe, 10, False) == xe
    assert dg._paired_end_votes(xl[:2], xe, 10, True) == xe
    assert dg._paired_end_votes([180, 200, 210], xe, 10, True) == xe
