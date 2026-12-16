import cv2
import numpy as np
import pytest

from ecgdig import exam
from ecgdig import reliability as rel
from ecgdig.digitize import einthoven_fuse
from ecgdig.extract import _edge_dn, _edge_up
from ecgdig.layouts import LEADS


def test_up_flat_above():
    c = np.full(12, 0.95, np.float32)
    c[1] = np.nextafter(c[2], np.float32(0))
    assert 1 <= _edge_up(c, 5, 6, 0.50) <= 2


def test_down_flat_above():
    c = np.full(12, 0.95, np.float32)
    c[10] = np.nextafter(c[9], np.float32(0))
    assert 9 <= _edge_dn(c, 5, 6, 0.50) <= 10


def test_up_crossing():
    assert abs(_edge_up([0.1, 0.9, 0.91], 1, 2, 0.3) - 0.25) < 1e-6


def test_down_crossing():
    assert abs(_edge_dn([0.91, 0.9, 0.1], 0, 1, 0.3) - 1.75) < 1e-6


def test_boundary():
    assert (_edge_up([1, 1], 0, 1, 0.5), _edge_dn([1, 1], 0, 1, 0.5)) == (-0.5, 1.5)


def test_before_fusion():
    a = np.zeros((12, 500))
    a[2, 35] = 2751
    a[6, 100] = 6.0
    a[9, 110] = np.inf
    hits = rel.suppress_spikes(a)
    assert sum(hits) == 2 and hits[2] == 1 and hits[9] == 1
    assert np.isnan(a[2, 35]) and a[6, 100] == 6.0
    fused = einthoven_fuse(a, np.isfinite(a).astype(float))
    assert np.nanmax(abs(fused[:6])) == 0.0


def test_domain():
    y = np.array([-1, -0.4, 15, 79.4, 80, np.inf, np.nan])
    assert rel.inside(y, 80).tolist() == [False, True, True, True, False, False, False]


def test_pulses():
    a = np.full((1320, 500, 3), 255, np.uint8)
    rows = list(range(180, 1300, 200))
    ext = [(100, 490)] * 6
    assert rel.pulse_evidence(a, a[:, :, 0] < 100, rows, ext, 10) is None
    for y in rows:
        pts = np.array([[80, y], [100, y], [100, y - 100], [150, y - 100], [150, y], [175, y]])
        cv2.polylines(a, [pts], False, (0, 0, 0), 3)
    p = rel.pulse_evidence(a, a[:, :, 0] < 100, rows, ext, 10)
    assert p and p["votes"] == 6 and p["gain"] == 10
    assert rel.pulse_evidence(a, a[:, :, 0] < 100, rows[:2], ext, 10) is None
    assert rel.pulse_evidence(a, a[:, :, 0] < 100, rows, [(410, 490)] * 6, 10) is None


def reading():
    return dict(
        quality=dict(score=0.85, leads={k: dict(flags=[]) for k in LEADS}),
        leads=LEADS,
        fs=500,
        signals=np.ones((12, 1250)),
        layout="3x4",
        layout_rows=[LEADS[:4]] * 3,
        layout_info=dict(parts=dict(limb=0.6)),
        duration_s=10,
        speed_mm_per_s=25,
        px_per_mm=10,
        horizontal_scale=1.0,
    )


def assess(r, n=12, **kwargs):
    return rel.assess_reading(r, n, None, [0] * 12, [], **kwargs)


def test_decision():
    a = reading()
    assert not assess(a)["review"]
    b = reading()
    b.update(duration_assumed=True, horizontal_scale=1.12, layout_info=dict(parts=dict(limb=0.99)))
    assert assess(b)["score"] < assess(a)["score"]
    assert "clock_scale" in assess(b)["flags"]
    b["signals"][:6] = np.nan
    assert assess(b)["named"] == 6 and "incomplete_names" in assess(b)["flags"]
    assert "incomplete_names" not in assess(b, 6)["flags"]
    assert "column_spacing" in assess(b, cuts=[500, 1125, 1750])["flags"]
    assert "column_spacing" not in assess(a, cuts=[500, 1125, 1750])["flags"]


def test_pale():
    page = np.full((800, 800, 3), 255, np.uint8)
    paper = np.ones((800, 800), bool)
    assert rel.pale_ink(page, paper, 10) is None
    for i in range(25, 800, 50):
        page[:, i] = page[i, :] = 90
    for y in [63, 193, 315, 464, 626, 764]:
        cv2.line(page, (35, y), (730, y + 10), (215, 215, 215), 3)
    assert rel.pale_ink(page, paper, 10) is not None
    page[50:70] = 0
    assert rel.pale_ink(page, paper, 10) is None


def test_expected(monkeypatch):
    calls = []

    def read(im, **kwargs):
        calls.append(kwargs["expected_names"])
        return {"layout": "free"}

    monkeypatch.setattr(exam, "digitize_robust", read)
    with pytest.raises(ValueError):
        exam.digitize_exam([1], reliable=True)
    for n in [1, 2, 4]:
        exam.digitize_exam([1] * n, reliable=True, row_model="row", page_model="page")
    assert calls == [12, 6, 6, 3, 3, 3, 3]


def test_disagreements():
    a = reading()
    b = reading()
    a["signals"][3] = np.nan
    b["duration_assumed"] = True
    b["horizontal_scale"] = 1.2
    a["reliability"] = assess(a)
    b["reliability"] = assess(b)
    check = rel.disagreement(a, b)
    assert check["both_flagged"] and not check["gain_disagrees"]
    assert rel.disagreement(None, b)["single_candidate"]
    assert check["scale_difference"] == pytest.approx(0.2)


def test_pulse_measurements():
    p = dict(x_start=60, x_end=120, top=38, foot=140)
    z = rel.pulse_rows([141], [None], [p], [(10.0, None)], ["R"], 800, 3, 10)
    assert z[0]["right"]["height_mm"] == 10.0
    assert z[0]["right"]["x_start"] == 679
    assert z[0]["left"] is None
