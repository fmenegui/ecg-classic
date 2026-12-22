"""The replay of the guard picks, per page, the reading the reader itself would keep."""

import json

import numpy as np

from benchmarks import guard_replay as g


def test_rejected():
    nan = float("nan")
    assert g.rejected(nan, 3.0, 0.9)  # good first reading
    assert g.rejected(None, 1.9, 0.5)  # flat paper
    assert not g.rejected(nan, 2.0, 0.84)
    assert not g.rejected(0.2, 1.0, 0.9)  # the robust arm had kept the first reading
    assert not g.rejected(nan, nan, 0.9)


def exam(snr, amplitudes, quality):
    names = [g.LEADS[:6], g.LEADS[6:]]
    return dict(
        leads={k: dict(snr=snr) for k in g.LEADS},
        diag=[dict(grid_res_mm=None if a else 0.1, grid_res_cell_mm=a) for a in amplitudes],
        lead_quality=[{k: quality for k in n} for n in names],
    )


def test_pages_of_one_exam_are_resolved_by_lead():
    b, r = exam(10.0, [0, 0], 0.5), exam(1.0, [3.0, 1.0], 0.5)
    assert g.pm_exam(b, r)[2] == [1.0] * 6 + [10.0] * 6


def test_kaggle(tmp_path):
    rows = [("1", 0.9, 3.0), ("2", 0.5, 3.0), ("3", 0.5, 1.0)]
    for name, lin in (("b", 100.0), ("r", 10.0)):
        res = [
            dict(
                id=i,
                type="0005",
                ok=True,
                kaggle_lin=lin,
                grid_residual=None,
                grid_residual_cell=a,
                lead_quality=dict(I=q),
            )
            for i, q, a in rows
        ]
        (tmp_path / name).write_text(json.dumps(dict(results=res)))
    keys, a = g.kaggle(tmp_path / "b", tmp_path / "r")
    assert np.array_equal(a[:, 2], [100.0, 10.0, 100.0])
