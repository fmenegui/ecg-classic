"""Hybrid mode: trace-ink map from a small network (ONNX) instead of the classical ink map.

The network only says where the ECG pen ink is in the rectified image (10 px/mm); grid, rows,
pulses, tracking, synthesis and constraints stay classical. Optional dependency: onnxruntime.
"""

from __future__ import annotations

import cv2
import numpy as np

_SESS = {}


def _session(path):
    if path not in _SESS:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        _SESS[path] = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return _SESS[path]


def predict(rect_bgr: np.ndarray, model_path: str, tile: int = 512, margin: int = 32) -> np.ndarray:
    """Probability (0..1) that each pixel is trace ink. Tiles with overlap (no seams)."""
    sess = _session(model_path)
    H, W = rect_bgr.shape[:2]
    x = rect_bgr[..., ::-1].astype(np.float32) / 255.0  # RGB
    out = np.zeros((H, W), np.float32)
    step = tile - 2 * margin
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            ya, xa = max(0, y0 - margin), max(0, x0 - margin)
            yb, xb = min(H, y0 + step + margin), min(W, x0 + step + margin)
            t = x[ya:yb, xa:xb]
            ph, pw = (-t.shape[0]) % 32, (-t.shape[1]) % 32  # encoders downsample by 32
            if ph or pw:
                t = np.pad(t, ((0, ph), (0, pw), (0, 0)), mode="edge")
            lg = sess.run(None, {"x": t.transpose(2, 0, 1)[None]})[0][0, 0]
            p = 1.0 / (1.0 + np.exp(-lg))
            p = p[: yb - ya, : xb - xa]
            oy, ox = y0 - ya, x0 - xa
            out[y0 : min(H, y0 + step), x0 : min(W, x0 + step)] = p[
                oy : oy + min(step, H - y0), ox : ox + min(step, W - x0)
            ]
    return out


from . import scope as _scope  # noqa: E402

_ROW_CACHE = _scope.register({})  # (model, image, strip) -> output, for the readings of one digitize() call
_array_key = _scope.array_key


def predict_row(rect_bgr: np.ndarray, yc: float, model_path: str, h: int = 512, xup: int = 1):
    """Row network: coverage (0..1) of the trace of the row whose baseline is near y = yc, in a
    strip of height h centred there. Returns (y0, P) with P of shape (h, W * xup) and y0 the
    strip's first image row (may be negative: the strip is padded with the image's edge).
    xup > 1: the strip is stretched horizontally by xup before the network (a network trained on
    stretched strips, hybrid/rowgen.py); column j of P is at image x = (j + 0.5) / xup - 0.5.
    The same strip of the same image is read once per digitize() call (the cache is emptied when
    the call returns): page_select reads a page with and without the page network, and both
    readings usually find the same rows."""
    if not _scope.active():
        return _predict_row(rect_bgr, yc, model_path, h, xup)
    key = (model_path, _array_key(rect_bgr), int(round(yc)), h, xup, bool(ROW_FLIP_TTA[0]), ROW_TILE, ROW_TILE_PAD)
    hit = _ROW_CACHE.get(key)
    if hit is None:
        hit = _ROW_CACHE[key] = _predict_row(rect_bgr, yc, model_path, h, xup)
    return hit[0], hit[1].copy()


def _predict_row(rect_bgr, yc, model_path, h, xup):
    sess = _session(model_path)
    H, W = rect_bgr.shape[:2]
    y0 = int(round(yc)) - h // 2
    ya, yb = max(0, y0), min(H, y0 + h)
    strip = rect_bgr[ya:yb]
    strip = np.pad(strip, ((ya - y0, y0 + h - yb), (0, 0), (0, 0)), mode="edge")
    if xup > 1:
        strip = cv2.resize(strip, (W * xup, h), interpolation=cv2.INTER_CUBIC)
    Wx = strip.shape[1]
    if xup > 1 and Wx > ROW_TILE + 2 * ROW_TILE_PAD:
        # stretched strips are long (~6,000 px): read them in overlapping tiles so the memory of
        # one image stays that of a 10 px/mm strip (the network sees +-ROW_TILE_PAD px of context)
        lg = np.empty((h, Wx), np.float32)
        a = 0
        while a < Wx:
            b = min(Wx, a + ROW_TILE)
            ta, tb = max(0, a - ROW_TILE_PAD), min(Wx, b + ROW_TILE_PAD)
            lg[:, a:b] = _run_strip(sess, strip[:, ta:tb])[:, a - ta : b - ta]
            a = b
    else:
        lg = _run_strip(sess, strip)
    if ROW_FLIP_TTA[0]:
        # left-right flip TTA (Kaggle 2nd, 3rd, 8th: +0.15-0.3 dB): the mirrored strip read and
        # mirrored back, logits averaged; cancels a directional bias of the trace position
        lf = (
            _run_tiled(sess, strip[:, ::-1])
            if (xup > 1 and Wx > ROW_TILE + 2 * ROW_TILE_PAD)
            else _run_strip(sess, np.ascontiguousarray(strip[:, ::-1]))
        )
        lg = 0.5 * (lg + lf[:, ::-1])
    return y0, (1.0 / (1.0 + np.exp(-lg))).astype(np.float32)


ROW_TILE, ROW_TILE_PAD = 2048, 256
ROW_FLIP_TTA = [False]


def _run_tiled(sess, strip):
    strip = np.ascontiguousarray(strip)
    h, Wx = strip.shape[:2]
    lg = np.empty((h, Wx), np.float32)
    a = 0
    while a < Wx:
        b = min(Wx, a + ROW_TILE)
        ta, tb = max(0, a - ROW_TILE_PAD), min(Wx, b + ROW_TILE_PAD)
        lg[:, a:b] = _run_strip(sess, strip[:, ta:tb])[:, a - ta : b - ta]
        a = b
    return lg


def _run_strip(sess, strip):
    """Network logits for one BGR strip (any width; padded to a multiple of 32 and cropped back)."""
    w = strip.shape[1]
    strip = np.pad(strip, ((0, 0), (0, (-w) % 32), (0, 0)), mode="edge")
    x = strip[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return sess.run(None, {"x": x})[0][0, 0][:, :w]


def decode_columns(P: np.ndarray, y0: int = 0, half: int = 3):
    """Per-column signal height from a row-network map trained on a sparse signal label (the
    signal's height split over 2 pixels): sub-pixel centroid within +-half px of the column's
    peak. Returns (y, conf) over the strip's columns; y in image rows (strip offset y0 added)."""
    H, W = P.shape
    k = np.argmax(P, axis=0)
    conf = P[k, np.arange(W)]
    rows = k[None, :] + np.arange(-half, half + 1)[:, None]
    ok = (rows >= 0) & (rows < H)
    w = np.where(ok, P[np.clip(rows, 0, H - 1), np.arange(W)[None, :]], 0.0)
    y = (w * rows).sum(0) / np.maximum(w.sum(0), 1e-9)
    # pixel-centre convention (row i is at y = i), as the classical centreline
    return y + y0, conf
