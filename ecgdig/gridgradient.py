"""Integrate local grid phase differences across noisy or missing regions."""

import cv2
import numpy as np
from scipy.fft import dctn, idctn


def differential_field(g, R):
    """Estimate displacement on a 1 mm mesh using weighted phase gradients.

    Demodulate the horizontal and vertical grid carriers separately. Adjacent
    phase differences determine local deformation modulo one period. Trust
    small differences where the carrier is strong. Fill unreliable edges with
    the gradients of the previous least-squares solution, with weak damping.
    """
    h, w = g.shape
    stride = round(R)
    H, W = h // stride, w // stride
    yy, xx = np.ogrid[:H, :W]
    # Mean-free Neumann solution of the Poisson equation on the grid of blocks.
    lam = 4 * (np.sin(np.pi * xx / (2 * W)) ** 2 + np.sin(np.pi * yy / (2 * H)) ** 2)
    lam[0, 0] = 1

    def solve(gx, gy):
        div = np.diff(gx, axis=1, prepend=0, append=0) + np.diff(gy, axis=0, prepend=0, append=0)
        return -idctn(dctn(div, norm="ortho") / lam, norm="ortho")

    def local(t):
        k = round(2 * R) * 2 + 1
        return cv2.GaussianBlur(t, (k, k), 0.85 * R)[stride // 2 :: stride, stride // 2 :: stride][:H, :W].copy()

    base = g - cv2.blur(g, (stride, stride))
    noise = np.sqrt(local(base * base) + 1e-9)
    phases = []
    for axis in (1, 0):
        arg = (np.arange(g.shape[axis], dtype=np.float32) * np.float32(-2 * np.pi / R)).reshape(
            (-1, 1) if axis == 0 else (1, -1)
        )
        z = local(base * np.cos(arg)) + 1j * local(base * np.sin(arg))
        phases.append(z / noise)
    support = np.minimum(abs(phases[0]), abs(phases[1]))
    if (support > 0.12).mean() < 0.08:
        return None
    fields = []
    for z in phases:
        weights = []
        gradients = []
        for axis in (1, 0):
            a, b = (z[:, :-1], z[:, 1:]) if axis else (z[:-1, :], z[1:, :])
            d = np.angle(a * b.conj()) * (R / (2 * np.pi))
            wt = np.minimum(1, abs(a * b) / 0.045) ** 2
            wt *= np.clip((0.4 * R - abs(d)) / (0.18 * R), 0, 1)
            weights.append(wt)
            gradients.append(d)
        u = solve(*[w * d for w, d in zip(weights, gradients)])
        for _ in range(12):
            update = []
            for ax, wt, d in zip((1, 0), weights, gradients):
                est = np.diff(u, axis=ax)
                update.append((1 - wt) * est * 0.98 + wt * d)
            u = solve(*update)
        u = cv2.GaussianBlur(u, (0, 0), 1.5)
        fields.append(u.astype(np.float32))
    # Invert measured -> nominal coordinates at the mesh vertices
    y, x = np.indices((H, W), dtype=np.float32)
    dx, dy = fields
    for _ in range(4):
        dx, dy = [
            cv2.remap(f, x + dx / stride, y + dy / stride, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for f in fields
        ]
    return dx, dy


def recover(g, R, coarse_quality):
    """Correct a fragmented 1 mm grid only if its 10 mm blocks improve."""
    h, w = g.shape
    stride = round(R)
    if stride < 4 or abs(R - stride) > 1e-6 or min(h, w) < 20 * R or coarse_quality >= 0.2:
        return None
    yy, xx = np.indices((h // stride, w // stride), dtype=np.float32)
    grid = g
    best = None
    score = coarse_quality
    for _ in range(2):
        f = differential_field(grid, R)
        if f is None:
            break
        dx, dy = f
        if best is not None:
            dx, dy = [
                a + cv2.remap(b, xx + dx / R, yy + dy / R, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for a, b in zip(f, best)
            ]
        # Keep the inverse map away from folds, including cell corners.
        if any(
            not np.isfinite(a).all()
            or np.max(np.abs(a)) > 15 * R
            or any(np.max(np.abs(np.diff(a, axis=k))) > 0.45 * R for k in (0, 1))
            for a in (dx, dy)
        ):
            break
        sx, sy = _dense(dx, dy, h, w, stride)
        sx += np.arange(w, dtype=np.float32)
        sy += np.arange(h, dtype=np.float32)[:, None]
        grid = cv2.remap(g, sx, sy, cv2.INTER_CUBIC)
        del sx, sy
        from .geometry import _tile_phases

        p = _tile_phases(grid, R, 10 * stride, 5 * stride)
        quality = (p[..., 2:4].min(-1) > 0.25).mean()
        if quality < score + 0.01:
            break
        best = (dx, dy)
        score = quality
    if best is None or score < max(0.12, coarse_quality + 0.05):
        return None
    dx, dy = best
    return (*_dense(dx, dy, h, w, stride), float(np.sqrt(np.mean(dx**2 + dy**2)) / R))


def _dense(dx, dy, h, w, stride):
    size = (dx.shape[1] * stride, dx.shape[0] * stride)
    return tuple(
        cv2.copyMakeBorder(cv2.resize(f, size), 0, h - size[1], 0, w - size[0], cv2.BORDER_REPLICATE) for f in (dx, dy)
    )
