"""Rectify paper by integrating the local phases of two printed grid periods."""

import cv2
import numpy as np
from scipy.fft import dctn, idctn


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _solve(z, weight, prior=None):
    """Weighted least squares on adjacent wrapped differences. Neumann DCT preconditioner."""
    h, w = z.shape
    y, x = np.ogrid[:h, :w]
    lam = (4 * (np.sin(np.pi * y / (2 * h)) ** 2 + np.sin(np.pi * x / (2 * w)) ** 2)).astype("f")
    lam[0, 0] = 1

    def pre(r):
        return idctn(dctn(r, norm="ortho") / lam, norm="ortho")

    def div(a, b):
        t = np.zeros((h, w), np.float32)
        t[:, 1:] += a
        t[:, :-1] -= a
        t[1:] += b
        t[:-1] -= b
        return t

    dx, dy = np.angle(z[:, :-1] * z[:, 1:].conj()), np.angle(z[:-1] * z[1:].conj())
    wx = np.minimum(weight[:, 1:], weight[:, :-1])
    wy = np.minimum(weight[1:], weight[:-1])
    if prior is not None:
        wx *= np.clip(2.4 - abs(dx - np.diff(prior, axis=1)), 0, 1)
        wy *= np.clip(2.4 - abs(dy - np.diff(prior, axis=0)), 0, 1)
        dx -= np.diff(prior, axis=1)
        dy -= np.diff(prior, axis=0)
    else:
        wx *= np.clip(2.4 - abs(dx), 0, 1)
        wy *= np.clip(2.4 - abs(dy), 0, 1)
    r = div(dx * wx, dy * wy)
    reg = 0.003 if prior is None else 0.012
    wx += reg
    wy += reg
    u = np.zeros_like(r)
    last = 0
    p = np.zeros_like(r)
    for i in range(40):
        f = pre(r)
        v = np.sum(f * r)
        if v < 1e-7:
            break
        p = f if i == 0 else f + (v / last) * p
        a = div(wx * np.diff(p, axis=1), wy * np.diff(p, axis=0))
        step = v / max(np.sum(p * a), 1e-12)
        u += step * p
        r -= step * a
        last = v
    return u if prior is None else u + prior


def _response(g, R):
    h, w = g.shape

    def sample(a):
        return cv2.resize(a, (w // R, h // R), interpolation=cv2.INTER_AREA)

    def block(a):
        return cv2.resize(a, (w // (R // 2), h // (R // 2)), interpolation=cv2.INTER_AREA)

    ridge = np.clip(g - cv2.blur(g, (R | 1, R | 1)), 0, 0.19)
    # Weight line contrast instead of the paper brightness.
    noise = sample(ridge**2)
    for axis in [1, 0]:
        phase = np.arange(g.shape[axis], dtype="f") * (-2 * np.pi / R)
        if not axis:
            phase = phase[:, None]
        fine = block(ridge * np.cos(phase)) + 1j * block(ridge * np.sin(phase))
        major = sample(ridge * np.cos(phase / 5)) + 1j * sample(ridge * np.sin(phase / 5))

        def smooth(a, s):
            return _blur(a.real, s) + 1j * _blur(a.imag, s)

        z = smooth(major, 3.2)
        q = abs(z) / np.sqrt(_blur(noise, 3.2) + 1e-6)
        w5 = np.clip((q - 0.017) / 0.075, 0, 1) ** 2
        u = _solve(z, w5) * 5
        a = smooth(fine, 1.65)
        q1 = abs(a) / np.sqrt(cv2.resize(_blur(noise, 0.9), a.shape[::-1]) + 1e-6)
        w1 = np.clip((q1 - 0.065) / 0.17, 0, 1) ** 2
        # Solve at 1 mm spacing after averaging the half cells.
        b = cv2.resize(a.real, z.shape[::-1]) + 1j * cv2.resize(a.imag, z.shape[::-1])
        v = _solve(b, cv2.resize(w1, z.shape[::-1]), u)
        # Match continuous phases locally, then project back onto the submillimetre grid.
        major_res = z * np.exp(1j * v / 5) * w5
        v -= np.angle(np.sum(major_res)) * 5
        v = cv2.resize(v, a.shape[::-1], interpolation=cv2.INTER_CUBIC)
        for per, carrier, wt, sigma in [
            (
                5,
                cv2.resize(z.real, a.shape[::-1]) + 1j * cv2.resize(z.imag, a.shape[::-1]),
                cv2.resize(w5, a.shape[::-1]),
                9,
            ),
            (1, a, w1, 4),
            (1, a, w1, 1.6),
        ]:
            diff = np.angle(carrier * np.exp(1j * v / per)) * per
            if per == 5:
                diff = 1.3 * np.tanh(diff / 1.3)
            else:
                v -= np.angle(np.sum(wt * carrier * np.exp(1j * v)))
                diff = np.angle(carrier * np.exp(1j * v))
            adj = _blur(diff * wt, sigma) / (_blur(wt, sigma) + 0.05)
            v -= adj
        yield _blur(v, 1.2) * R / (2 * np.pi)


def unbend(g, R):
    h, w = g.shape
    dx, dy = _response(g, R)
    stride = R // 2
    y, x = np.indices(dx.shape, dtype="f")

    def at(t):
        return cv2.remap(t, x + u / stride, y + v / stride, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    u, v = dx, dy
    for _ in range(6):
        u, v = at(dx), at(dy)
    for _ in range(5):
        a, b = np.gradient(u, stride)
        c, d = np.gradient(v, stride)
        det = (1 + b) * (1 + c) - a * d
        weak = ((det < 0.45) | (det > 2.1) | (1 + b < 0.5) | (1 + c < 0.5)).astype("f")
        if not weak.any():
            break
        m = _blur(cv2.dilate(weak, np.ones((9, 9), np.uint8)), 2)
        u, v = [f + m * (_blur(f, 3) - f) for f in (u, v)]
    return cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR), cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)


def needs_retry(residual):
    return residual is None or not np.isfinite(residual) or round(float(residual), 3) > 0.44


def rectify_lattice(out, pap, R):
    """Apply a nonfolding inverse displacement only when measured grid support improves."""
    from .geometry import _tile_phases, grid_map

    if R != 10 or min(pap.shape) < 400:
        return None
    g = grid_map(out, pap)

    def support(im):
        p = _tile_phases(im, R, 100, 50)
        return float((p[..., 2:4].min(-1) > 0.25).mean())

    q = support(g)
    x, y = unbend(g, 10)
    a, b = np.gradient(x[::3, ::3], 3)
    c, d = np.gradient(y[::3, ::3], 3)
    if not np.all((1 + b) * (1 + c) - a * d > 0.1):
        return None
    rms = float(np.sqrt(np.mean(x[::5, ::5] ** 2 + y[::5, ::5] ** 2)) / R)
    x += np.arange(g.shape[1], dtype="f")
    y += np.arange(g.shape[0], dtype="f")[:, None]
    strength = support(cv2.remap(g, x, y, cv2.INTER_CUBIC))
    if strength < max(q + 0.025, 0.045):
        return None
    image = cv2.remap(out, x, y, cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    paper = cv2.remap(pap, x, y, cv2.INTER_NEAREST)
    return image, paper, rms, q, strength


def neural_retry(layout, score, parts, scale, support):
    """Escalate unreliable classical reads. Skip if dewarping abstained."""
    return bool(support) and (
        layout == "rows" or score < 0.72 or scale < 0.9 or scale > 1.1 or parts.get("limb", 0) < 0
    )
