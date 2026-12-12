"""Geometry-only checks with a known inverse mapping."""

import numpy as np
import pytest

from ecgdig import geometry


def grid(shear):
    y, x = np.indices((600, 600), dtype=np.float32)

    def lines(z):
        return np.exp(-0.5 * ((z + 5) % 10 - 5) ** 2)

    u = x - shear * (y - 300)
    v = y - shear * (x - 300)
    gray = 210 - 26 * (lines(u) + lines(v)) - 45 * (lines(u / 5) + lines(v / 5))
    gray = np.clip(gray + np.random.default_rng(17).normal(0, 12, x.shape), 0, 255)
    return x, y, np.repeat(gray.astype(np.uint8)[..., None], 3, 2)


@pytest.mark.parametrize("shear", [0.08, 0.10, 0.12])
def test_retry_recovers_shear(shear, monkeypatch):
    x, y, img = grid(shear)
    paper = np.ones_like(x)
    monkeypatch.setattr(geometry, "DENSE_GRID_RETRY", [False])
    assert geometry._local_field(img, paper, 10) is None
    monkeypatch.setattr(geometry, "DENSE_GRID_RETRY", [True])
    dx, dy, _ = geometry._local_field(img, paper, 10)
    err = (dx - shear * (y + dy - 300)) ** 2 + (dy - shear * (x + dx - 300)) ** 2
    assert np.sqrt(err[50:-50, 50:-50].mean()) / 10 < 0.35


def test_retry_flat_and_sparse(monkeypatch):
    x, _, img = grid(0)
    paper = np.ones_like(x)
    monkeypatch.setattr(geometry, "DENSE_GRID_RETRY", [False])
    original = geometry._local_field(img, paper, 10)
    monkeypatch.setattr(geometry, "DENSE_GRID_RETRY", [True])
    for before, after in zip(original, geometry._local_field(img, paper, 10)):
        np.testing.assert_array_equal(before, after)
    assert geometry._local_field(img, x < 60, 10) is None
    assert geometry._local_field(np.full_like(img, 255), paper, 10) is None
