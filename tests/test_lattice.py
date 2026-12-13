"""Regression tests independent of ECG reference signals and trained models."""

import numpy as np
import pytest

from ecgdig import geometry, inkmodel
from ecgdig.lattice import needs_retry, rectify_lattice, unbend
from ecgdig.robust import _settings, choose, estimate_offsets, retime


def test_inverse_grid():
    y, x = np.indices((600, 900), dtype="f")

    def field(x, y):
        return 7 * np.sin(y * 2 * np.pi / 360), 5 * np.sin(x * 2 * np.pi / 350)

    def grid(t):
        return sum(a * np.exp(-(((t + p / 2) % p - p / 2) ** 2) / 1.7) for p, a in [(50, 0.11), (10, 0.055)])

    dx, dy = field(x, y)
    g = grid(x - dx) + grid(y - dy) + np.random.default_rng(47).normal(0, 0.007, x.shape).astype("f")
    u, v = unbend(g, 10)
    fx, fy = field(x + u, y + v)
    for e in (u - fx, v - fy):
        a = e[75:-75, 75:-75]
        assert np.percentile(abs(a - np.median(a)), 95) < 1.5


def test_blank_abstains():
    image = np.full((450, 550, 3), 255, np.uint8)
    assert rectify_lattice(image, image[:, :, 0], 10) is None
    assert rectify_lattice(image, image[:, :, 0], 8) is None


def test_gates():
    assert needs_retry(None) and needs_retry(np.nan) and needs_retry(0.45)
    assert not needs_retry(0.44)
    a = dict(layout="6x2", quality=dict(score=0.8), diag=dict(parts={}, pulses=3, duration_assumed=False, support=None))
    assert choose(a, a) == "original"
    b = dict(a, diag=dict(a["diag"], support=(0.05, 0.25)))
    assert choose(a, b) == "classic"
    assert choose(a, b, dict(b, quality=dict(score=0.9))) == "net"
    assert choose(a, dict(b, layout="rows")) == "original"


def test_clock_requires_independent_edges():
    r = dict(
        x=100, layout="3x4", n=3, rot="None", xe=[118, 118, 118.1], weak=[101, 100], xl=[], width=2499.5, cuts=None
    )
    assert estimate_offsets(r, "3x4") == [18] * 4
    for changes in [dict(weak=[]), dict(rot="90"), dict(xe=[118, 118, 130]), dict(n=7), dict(width=2450)]:
        assert estimate_offsets(dict(r, **changes), "3x4") is None
    assert estimate_offsets(dict(r, cuts=[730, 1359, 1988]), "3x4") == [6, 10, 14, 18]


def test_retime_preserves_gaps_and_does_not_wrap():
    s = np.full((1, 5000), np.nan)
    s[0, 1250:2500] = np.arange(1250)
    s[0, 1300] = np.nan
    y = retime(s, ["aVR"], "3x4", [0, 7, 14, 21])
    assert y[0, 1250] == 14 and np.isnan(y[0, 1286])
    assert np.isnan(y[0, :1250]).all() and np.isnan(y[0, 2486:]).all()
    assert s[0, 1250] == 0
    with pytest.raises(ValueError):
        retime(s[:, :2500], ["I"], "3x4", [1] * 4)


def test_switches_restored_on_error():
    old = geometry.DENSE_GRID_RETRY[0], inkmodel.ROW_TILE
    with pytest.raises(ValueError), _settings():
        inkmodel.ROW_TILE = 999
        assert geometry.DENSE_GRID_RETRY[0]
        raise ValueError
    assert old == (geometry.DENSE_GRID_RETRY[0], inkmodel.ROW_TILE)
