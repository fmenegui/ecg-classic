"""ecgdig.export: CSV, JSON, WFDB and the redrawn printout from a reading."""

import json

import numpy as np
import pytest

from ecgdig import export

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@pytest.fixture
def res():
    t = np.arange(5000) / 500
    sig = np.vstack([np.sin(2 * np.pi * 1.1 * t + k) * (0.5 + 0.1 * k) for k in range(12)])
    sig[3, :1250] = np.nan  # a 3x4 column that was not printed
    return dict(signals=sig, fs=500, leads=LEADS, layout="3x4+1", gain_mm_per_mv=10.0, debug_image=np.zeros((4, 4, 3)),
                quality=dict(score=0.8))  # fmt: skip


def test_csv(res):
    text = export.to_csv(res)
    rows = text.strip().split("\n")
    assert rows[0] == "t," + ",".join(LEADS) and len(rows) == 5001
    first = rows[1].split(",")
    assert first[0] == "0.00000" and first[4] == ""  # aVR not read at t = 0
    back = np.array([[float(v) if v else np.nan for v in r.split(",")[1:]] for r in rows[1:]]).T
    assert np.allclose(back, res["signals"], atol=1e-5, equal_nan=True)


def test_json_has_no_arrays(res):
    meta = json.loads(export.to_json(res))
    assert meta["layout"] == "3x4+1" and "signals" not in meta and "debug_image" not in meta
    assert meta["quality"]["score"] == 0.8


def test_wfdb_roundtrip(res):
    head, data = export.to_wfdb(res, "rec")
    lines = head.strip().split("\n")
    assert lines[0] == "rec 12 500 5000"
    assert [ln.split()[-1] for ln in lines[1:13]] == LEADS
    d = np.frombuffer(data, "<i2").reshape(5000, 12).T
    assert d[3, 0] == -32768 and d[3, 2000] != -32768  # missing value where nothing was read
    ok = d != -32768
    assert np.allclose(d[ok] / 1000.0, res["signals"][ok], atol=6e-4)
    for k, ln in enumerate(lines[1:13]):  # first value and checksum as WFDB defines them
        f = ln.split()
        assert int(f[5]) == int(d[k, 0])
        cs = int(d[k].astype(np.int64).sum()) & 0xFFFF
        assert int(f[6]) == (cs - 0x10000 if cs >= 0x8000 else cs)


def test_printout(res):
    img = export.render_printout(res["signals"], LEADS, 500, width=1100)
    assert img.dtype == np.uint8 and img.shape[1] == 1100 and img.shape[0] > 400
    assert (img < 60).any()  # traces drawn
    blank = export.render_printout(None, width=1100)
    assert not (blank < 60).any() or (blank < 60).mean() < (img < 60).mean()
    assert export.png(img)[:4] == b"\x89PNG" and export.jpg(img)[:2] == b"\xff\xd8"
