"""Training scripts of the hybrid reader, run for a couple of steps on the CPU with tiny inputs
(the smoke test the infrastructure rules ask for before a paid run, without a pod): every script
must train, validate, save and export an ONNX model that onnxruntime loads with the inference
contract. Needs torch and segmentation_models_pytorch; the GPU renderer (ecg_gpu, from
ecg-torch-renderer) for the page, dewarp, restore, grid and rendered-strip generators."""

import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "hybrid"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import ecg_gpu  # noqa: F401

    HAVE_RENDERER = True
except Exception:  # noqa: BLE001
    HAVE_RENDERER = False
renderer = pytest.mark.skipif(not HAVE_RENDERER, reason="ecg-torch-renderer (ecg_gpu) not installed")
# memory-heavy (trainings, the 100 MB networks): with pytest-xdist run them on one worker
# (`-n 2 --dist loadgroup`), or two of them side by side exhaust a 7 GB machine
pytestmark = [pytest.mark.xdist_group("heavy"), pytest.mark.slow]


@pytest.fixture(autouse=True)
def small_pages(monkeypatch):
    monkeypatch.setenv("RENDER_PAGE", "420x594")
    monkeypatch.delenv("ECG_BANK", raising=False)
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.delenv("ROWGEN_XUP", raising=False)
    import rowgen

    yield
    rowgen.XUP[0] = 1  # train_gpu --xup sets it for the process


def _run(mod, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [mod.__name__ + ".py"] + [str(a) for a in argv])
    mod.main()


def _onnx_ok(path, shape, out_ch):
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    y = s.run(None, {"x": np.zeros(shape, np.float32)})[0]
    assert y.shape[1] == out_ch
    return y


# --------------------------------------------------------------------- pure torch helpers


def test_train_gpu_augmentations():
    import train_gpu as T

    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 3, 64, 64)
    y = (torch.rand(4, 1, 64, 64) > 0.9).float()
    xa, ya = T.gpu_aug(x, y, g)
    assert xa.shape == x.shape and ya.shape == y.shape and 0 <= float(xa.min()) and float(xa.max()) <= 1
    xa2, _ = T.gpu_aug(x, y, g, rot=False)
    assert xa2.shape == x.shape
    assert T.render_aug(x, g).shape == x.shape
    h = T.heavy_aug(x, g, 1.0)
    assert h.shape == x.shape and not torch.equal(h, x)
    assert torch.equal(T.heavy_aug(x, g, 0.0), x)
    d = T.dice_loss(torch.full((2, 1, 8, 8), 10.0), torch.ones(2, 1, 8, 8))
    assert float(d) < 0.01


def test_realpool(tmp_path):
    import cv2
    import rowgen
    import train_gpu as T

    rng = np.random.default_rng(0)
    for k in range(10):  # chunk 9 is held out for validation
        jp, hs = [], []
        for _ in range(3):
            im = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            jp.append(cv2.imencode(".jpg", im)[1].tobytes())
            h = np.full(64, 30.5, np.float16)
            h[:5] = np.nan
            hs.append(h)
        np.savez(tmp_path / f"chunk_{k:04d}.npz", jpg=np.array(jp, dtype=object), h=np.stack(hs))
    pool = T.RealPool(tmp_path, cap=20)
    assert pool.batch(2) is None
    assert pool.refresh() == 20 and len(pool.val_jpg) == 3
    assert pool.refresh() == 20  # no new chunk
    x, y = pool.batch(4)
    assert x.shape == (4, 3, 64, 64) and y.shape == (4, 1, 64, 64)
    np.testing.assert_allclose(y[0, 0, 30:32, 10].numpy(), [0.5, 0.5])
    rowgen.XUP[0] = 2
    try:
        x2, y2 = T.RealPool.decode(pool.jpg[0], pool.h[0])  # one height per base column
        assert x2.shape == (3, 64, 128) and y2.shape == (1, 64, 128)
        x3, y3 = T.RealPool.decode(pool.jpg[0], np.repeat(pool.h[0], 2))  # labelled at stretched columns
        assert y3.shape == (1, 64, 128)
    finally:
        rowgen.XUP[0] = 1


def test_stream_and_cpus():
    import train_gpu as T

    assert T._cpus() >= 1
    x, y = next(iter(T.Stream(64, 0, "gen")))
    assert x.shape == (3, 64, 64) and y.shape == (1, 64, 64)


def test_gridgen_losses():
    import gridgen

    n, H, W = 2, 32, 48
    u = torch.linspace(0, 20, W)[None, None].expand(n, H, W)
    v = torch.linspace(0, 12, H)[None, :, None].expand(n, H, W)
    tw = 2 * np.pi
    y = torch.stack(
        [
            torch.cos(tw * u / 5),
            torch.sin(tw * u / 5),
            torch.cos(tw * v / 5),
            torch.sin(tw * v / 5),
            torch.cos(tw * u),
            torch.sin(tw * u),
            torch.cos(tw * v),
            torch.sin(tw * v),
            torch.ones(n, H, W),
            torch.ones(n, H, W),
        ],
        1,
    )  # + confidence and 1 mm weight
    out = y[:, :9].clone()
    out[:, 8] = 8.0  # confidence logit
    assert float(gridgen.phase_loss(out, y)) < 0.05
    e1, e5 = gridgen.phase_error_mm(out, y)
    assert float(e1.median()) < 0.05 and float(e5.median()) < 0.05
    dec = gridgen.decode(out)
    assert dec is not None
    prob = torch.zeros(40, 40)
    prob[10, 12] = 0.9
    prob[30, 25] = 0.8
    pk = gridgen.peaks(prob)
    assert pk.shape == (2, 2)


# --------------------------------------------------------------------- generators on the renderer


@renderer
def test_pagegen_batch_and_degrade():
    import pagegen

    ps = pagegen.PageStructure("cpu", canvas=(128, 192), pages=1, photo_frac=0.5, heavy=1.0, reuse=2, buf_size=2)
    x, t, w = ps.batch()
    assert x.shape[1:] == (3, 128, 192) and t.shape[1:] == (3, 128, 192) and w.shape[1:] == (1, 128, 192)
    x2, _, _ = ps.batch()  # from the reuse buffer
    assert x2.shape == x.shape
    g = torch.Generator().manual_seed(1)
    d = pagegen.degrade(x, g, heavy=1.0)
    assert d.shape == x.shape and 0 <= float(d.min()) and float(d.max()) <= 1
    assert pagegen._blur(x, 0.0).shape == x.shape


@renderer
def test_rendergen_strips_and_rectify():
    import rendergen

    ts = rendergen.TorchStrips("cpu", size=128, pages=1, photo_frac=1.0)
    got = ts.batch(4)
    if got is not None:
        x, y = got
        assert x.shape[1:] == (3, 128, 128) and y.shape[1:] == (1, 128, 128)
    ts0 = rendergen.TorchStrips("cpu", size=128, pages=1, photo_frac=0.0)
    x, y = ts0.batch(4)
    assert len(x) == 4


@renderer
def test_gridgen_generators():
    import gridgen

    gp = gridgen.GridPhase("cpu", size=96, pages=1)
    x, y = gp.batch(2)
    assert tuple(x.shape) == (2, 3, 96, 96) and tuple(y.shape) == (2, 10, 96, 96)
    gq = gridgen.GridPoints("cpu", size=96, pages=1)
    x, y = gq.batch(2)
    assert x.shape == (2, 3, 96, 96) and y.shape[1] == 1


# --------------------------------------------------------------------- training scripts end to end


def test_train_cpu_unet(tmp_path, monkeypatch):
    import train

    _run(train, ["--steps", 2, "--batch", 2, "--size", 64, "--workers", 0, "--out", tmp_path], monkeypatch)
    _onnx_ok(tmp_path / "trace_seg.onnx", (1, 3, 64, 64), 1)
    _run(
        train,
        [
            "--steps",
            1,
            "--batch",
            2,
            "--size",
            64,
            "--workers",
            0,
            "--out",
            tmp_path,
            "--init",
            tmp_path / "unet.pt",
            "--minutes",
            5,
        ],
        monkeypatch,
    )


def test_train_gpu_gen(tmp_path, monkeypatch):
    import train_gpu

    _run(
        train_gpu,
        [
            "--gen",
            "gen",
            "--steps",
            2,
            "--batch",
            2,
            "--size",
            64,
            "--workers",
            1,
            "--val",
            4,
            "--encoder",
            "resnet18",
            "--weights",
            "none",
            "--heavy",
            0.5,
            "--out",
            tmp_path,
        ],
        monkeypatch,
    )
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["gen"] == "gen" and meta["steps"] == 2
    _onnx_ok(tmp_path / "trace_seg.onnx", (1, 3, 64, 96), 1)


def test_train_gpu_rowgen_real(tmp_path, monkeypatch):
    """Row network with --xup 2, real and ecg-image-kit strip pools, resumed from a checkpoint."""
    import cv2
    import train_gpu

    rng = np.random.default_rng(0)
    for d in ("real", "eik"):
        (tmp_path / d).mkdir()
        for k in range(10):
            jp = [
                cv2.imencode(".jpg", rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))[1].tobytes() for _ in range(2)
            ]
            np.savez(
                tmp_path / d / f"chunk_{k:04d}.npz",
                jpg=np.array(jp, dtype=object),
                h=np.full((2, 64), 31.2, np.float16),
            )
    out = tmp_path / "out"
    args = [
        "--gen",
        "rowgen",
        "--xup",
        2,
        "--steps",
        2,
        "--batch",
        4,
        "--size",
        64,
        "--workers",
        1,
        "--val",
        4,
        "--encoder",
        "resnet18",
        "--weights",
        "none",
        "--real-dir",
        tmp_path / "real",
        "--real-frac",
        0.25,
        "--eik-dir",
        tmp_path / "eik",
        "--eik-frac",
        0.25,
        "--out",
        out,
    ]
    _run(train_gpu, args, monkeypatch)
    assert json.loads((out / "meta.json").read_text())["xup"] == 2
    _run(train_gpu, args, monkeypatch)  # unet.pt exists: resumes
    with pytest.raises(SystemExit):
        _run(train_gpu, ["--gen", "gen", "--xup", 2, "--out", out], monkeypatch)


@renderer
def test_train_gpu_gridphase(tmp_path, monkeypatch):
    import train_gpu

    _run(
        train_gpu,
        [
            "--gen",
            "gridphase",
            "--steps",
            2,
            "--batch",
            2,
            "--size",
            64,
            "--val",
            16,
            "--encoder",
            "resnet18",
            "--weights",
            "none",
            "--out",
            tmp_path,
        ],
        monkeypatch,
    )
    assert (tmp_path / "unet_best.pt").exists()


@renderer
def test_train_gpu_render_frac(tmp_path, monkeypatch):
    import train_gpu

    _run(
        train_gpu,
        [
            "--gen",
            "rowgen",
            "--steps",
            2,
            "--batch",
            4,
            "--size",
            64,
            "--workers",
            1,
            "--val",
            4,
            "--encoder",
            "resnet18",
            "--weights",
            "none",
            "--render-frac",
            0.5,
            "--render-photo",
            0.5,
            "--out",
            tmp_path,
        ],
        monkeypatch,
    )
    assert (tmp_path / "trace_seg.onnx").exists()


@renderer
def test_train_page(tmp_path, monkeypatch):
    import train_page

    _run(
        train_page,
        [
            "--steps",
            2,
            "--pages",
            1,
            "--canvas",
            "128x192",
            "--val",
            2,
            "--weights",
            "none",
            "--reuse",
            2,
            "--out",
            tmp_path,
        ],
        monkeypatch,
    )
    _onnx_ok(next(tmp_path.glob("*.onnx")), (1, 3, 128, 192), 15)


@renderer
def test_train_restore(tmp_path, monkeypatch):
    import train_restore

    _run(train_restore, ["--minutes", 0.02, "--crops", 2, "--crop", 128, "--out", tmp_path], monkeypatch)
    _onnx_ok(next(tmp_path.glob("*.onnx")), (1, 3, 128, 128), 3)


@renderer
def test_train_dewarp(tmp_path, monkeypatch):
    import train_dewarp

    _run(train_dewarp, ["--steps", 2, "--pages", 1, "--val", 2, "--weights", "none", "--out", tmp_path], monkeypatch)
    _onnx_ok(next(tmp_path.glob("*.onnx")), (1, 3, 512, 704), 3)


def test_startnet_synth_and_train(tmp_path, monkeypatch):
    import startnet

    rng = np.random.default_rng(3)
    page, k, starts, src = startnet._synth_page(rng)
    assert src == "cv2" and len(starts) >= 3 and k > 0
    X, Y, s = startnet._work(("/nonexistent", 11, 2, str(tmp_path)))
    assert s in ("cv2",) or s.startswith("error")
    if s == "cv2":
        assert len(X) == len(Y) and X[0].shape == (startnet.CH, startnet.CW * startnet.XUP, 3)
    crops = np.random.default_rng(0).integers(0, 255, (300, startnet.CH, startnet.CW * startnet.XUP, 3), dtype=np.uint8)
    np.savez(tmp_path / "c.npz", x=crops, y=np.random.default_rng(1).uniform(-3, 3, 300).astype(np.float32))
    out = tmp_path / "start.onnx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "startnet.py",
            "train",
            "--data",
            str(tmp_path / "c.npz"),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch",
            "16",
        ],
    )
    startnet.main()
    import onnxruntime as ort

    d = ort.InferenceSession(str(out)).run(
        None, {"x": np.zeros((2, 3, startnet.CH, startnet.CW * startnet.XUP), np.float32)}
    )[0]
    assert d.shape == (2, 1) and json.loads(open(str(out) + ".json").read())["xup"] == startnet.XUP
