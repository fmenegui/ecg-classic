"""Synthetic-only checks. The optional CPU training job provides torch."""

import pytest

torch = pytest.importorskip("torch")
from hybrid.fit_head import col_targets, column_loss


def test_labels_and_gradients():
    y = torch.zeros(1, 1, 24, 12)
    y[0, 0, 7, 2:4] = 1.0
    y[0, 0, 19, 4:9] = 1.0
    y[0, 0, 6, 2] = 0.25
    y[0, 0, 7, 2] = 0.75
    keep, pos, steep = col_targets(y)
    assert keep.sum() == 7
    assert pos[0, 0, 2].item() == pytest.approx(6.75)
    assert steep[0, 0, 3] and not steep[0, 0, 1]
    a = torch.full_like(y, -4.0, requires_grad=True)
    loss = column_loss(a, y)
    loss.backward()
    assert torch.isfinite(a.grad).all()
    assert a.grad[0, 0, 19, 4] < a.grad[0, 0, 19, 8] < 0
    assert a.grad[0, 0, 19, 9] > 0
    assert column_loss(torch.where(y > 0.5, 4.0, -4.0), y) < loss
