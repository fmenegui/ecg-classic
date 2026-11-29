"""Train the trace segmenter on a GPU (RunPod pod, see hybrid/gpu/pod.sh) and export ONNX.

    python hybrid/train_gpu.py --minutes 120 --encoder resnet34 --out /workspace/out

Same task and data as hybrid/train.py (generic synthetic crops from hybrid/gen.py, label =
pen coverage before the degradations), with a larger U-Net (pretrained encoder from
segmentation_models_pytorch), mixed precision and many data workers. The ONNX output is a
drop-in replacement for Config(ink_model=...).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen  # noqa: E402
import rowgen  # noqa: E402

GENS = {"gen": gen.sample, "rowgen": rowgen.sample}
sample = gen.sample


SELECT_BY_IOU = [False]  # True: the former rule (mask IoU) for the best checkpoint


def _cpus():
    """CPUs this container may really use: the cgroup quota (a RunPod pod sees all the host's
    cores in os.cpu_count(), e.g. 94, but gets ~16), else the affinity mask."""
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            return max(1, int(float(q) / float(p)))
    except Exception:  # noqa: BLE001
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // p)
    except Exception:  # noqa: BLE001
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)


def _worker_init(_):
    # one thread per data worker: torch and OpenCV would each start one thread per HOST core
    # (94 on a RunPod pod) inside every worker and stall the machine
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)


class RealPool:
    """Real strips written by realstrips_build.py (chunk_*.npz in a directory, appearing while we
    train). Keeps the most recent `cap` strips in memory; empty until the first chunk lands."""

    def __init__(self, d, cap=20000, seed=0, holdout_every=10):
        self.d, self.cap = Path(d), cap
        self.seen, self.jpg, self.h = set(), [], []
        self.rng = np.random.default_rng(seed)
        self.val_jpg, self.val_h = [], []  # every 10th chunk: validation of real strips
        self.holdout_every = holdout_every

    def refresh(self):
        import cv2  # noqa: F401

        for f in sorted(self.d.glob("chunk_*.npz")):
            if f.name in self.seen:
                continue
            self.seen.add(f.name)
            z = np.load(f, allow_pickle=True)
            k = int(f.stem.split("_")[1])
            if k % self.holdout_every == self.holdout_every - 1 and len(self.val_jpg) < 512:
                self.val_jpg += list(z["jpg"])
                self.val_h += list(z["h"])
                continue
            self.jpg += list(z["jpg"])
            self.h += list(z["h"])
        if len(self.jpg) > self.cap:
            self.jpg, self.h = self.jpg[-self.cap :], self.h[-self.cap :]
        return len(self.jpg)

    @staticmethod
    def decode(jpg, h):
        import cv2

        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        S = im.shape[0]
        hh = np.asarray(h, np.float32)
        xup = rowgen.XUP[0]
        if xup > 1 and len(hh) == im.shape[1] * xup:  # labelled at the stretched columns (realstrips --xup)
            im = cv2.resize(im, (im.shape[1] * xup, S), interpolation=cv2.INTER_CUBIC)
        elif xup > 1:
            # stretched like the synthetic strips; the label between two base columns is
            # interpolated (the real strips store one height per 10 px/mm column)
            im = cv2.resize(im, (im.shape[1] * xup, S), interpolation=cv2.INTER_CUBIC)
            xb = np.arange(len(hh), dtype=np.float64)
            xh = (np.arange(len(hh) * xup) + 0.5) / xup - 0.5
            ok = np.isfinite(hh)
            hi = np.interp(xh, xb[ok], hh[ok]) if ok.sum() >= 2 else np.full(len(xh), np.nan)
            near = np.interp(xh, xb, (~ok).astype(float)) > 0.0
            hi[near] = np.nan
            hh = hi.astype(np.float32)
        lab = np.zeros((S, len(hh)), np.float32)
        c = np.flatnonzero(np.isfinite(hh))
        i = np.floor(hh[c]).astype(int)
        f = hh[c] - i
        ok = (i >= 0) & (i + 1 < S)
        lab[i[ok], c[ok]] = 1 - f[ok]
        lab[i[ok] + 1, c[ok]] = f[ok]
        x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(lab)[None]

    def batch(self, n):
        if not self.jpg or n <= 0:
            return None
        idx = self.rng.integers(0, len(self.jpg), n)
        got = [self.decode(self.jpg[i], self.h[i]) for i in idx]
        return torch.stack([g[0] for g in got]), torch.stack([g[1] for g in got])


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, size, seed, gen_name="gen"):
        self.size, self.seed, self.gen_name = size, seed, gen_name

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919 + int(time.time() * 1000) % 100000)
        while True:
            im, lb = GENS[self.gen_name](rng, self.size)
            x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0  # RGB
            yield x, torch.from_numpy(lb)[None]


def gpu_aug(x, y, g, rot=True):
    """Cheap augmentations on the GPU, so that one generated batch can feed several steps (the CPU crop
    generator is the bottleneck). The label moves with the image; colour changes keep it."""
    if torch.rand(1, generator=g).item() < 0.5:
        x, y = x.flip(3), y.flip(3)
    if torch.rand(1, generator=g).item() < 0.5:
        x, y = x.flip(2), y.flip(2)
    if rot:  # not for row strips: the row runs horizontally through the centre
        k = int(torch.randint(0, 4, (1,), generator=g))
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    n = x.shape[0]
    dev = x.device
    x = x[:, torch.randperm(3, generator=g).to(dev)]  # ink / grid / paper colours
    gam = torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.4, 0.4))  # tone curve
    x = x.clamp(1e-4, 1) ** gam
    c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3)  # contrast and brightness
    b = torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.1, 0.1)
    x = (x - 0.5) * c + 0.5 + b
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.04)
    return x.clamp(0, 1), y


def render_aug(x, g):
    """Capture degradations for the clean rendered documents: blur, colour/contrast, noise."""
    n = x.shape[0]
    dev = x.device
    out = []
    for i in range(n):
        xi = x[i : i + 1]
        s = float(torch.rand(1, generator=g)) * 1.6
        if s > 0.3:
            k = int(2 * round(3 * s) + 1)
            ax = torch.arange(k, device=dev, dtype=xi.dtype) - k // 2
            w = torch.exp(-(ax**2) / (2 * s * s))
            w = w / w.sum()
            xi = F.conv2d(F.pad(xi, (k // 2,) * 4, mode="replicate"), w.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
            xi = F.conv2d(xi, w.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)
        out.append(xi)
    x = torch.cat(out)
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.8, 1.1) + torch.empty(n, 1, 1, 1, device=dev).uniform_(
        -0.1, 0.05
    )
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.05)
    return x.clamp(0, 1)


HEAVY_DOWN_MAX = [6.0]  # largest down-and-up sampling factor of heavy_aug (--heavy-down-max)
HEAVY_BLUR_MAX = [5.0]  # largest blur sigma of heavy_aug, px at 10 px/mm (--heavy-blur-max)


def heavy_aug(x, g, frac):
    """Severe capture degradations on a share of the batch (photo of a page shot too small, out of
    focus, over/under exposed, extreme tone curve): down-and-up sampling by 2-6x, blur up to
    sigma 5 px, gamma 1/8-8, brightness +-0.6 (the sampling and blur limits are settable). The
    sparse label stays where it is. No test image is used: these are generic photo degradations."""
    n = x.shape[0]
    dev = x.device
    sel = torch.rand(n, generator=g) < frac
    if not bool(sel.any()):
        return x
    out = x.clone()
    H, W = x.shape[2:]
    for i in torch.nonzero(sel).flatten().tolist():
        xi = x[i : i + 1]
        r = float(torch.rand(1, generator=g))
        if r < 0.5:  # low resolution
            # log-uniform from 2x to the largest factor (2-6x: as before up to 6)
            k = (
                float(
                    np.exp(np.log(2.0) + (np.log(HEAVY_DOWN_MAX[0]) - np.log(2.0)) * float(torch.rand(1, generator=g)))
                )
                if HEAVY_DOWN_MAX[0] > 6.0
                else 2.0 + 4.0 * float(torch.rand(1, generator=g))
            )
            xi = F.interpolate(
                F.interpolate(xi, size=(max(8, int(H / k)), max(8, int(W / k))), mode="area"),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
        if float(torch.rand(1, generator=g)) < 0.5:  # blur
            s = 1.0 + (HEAVY_BLUR_MAX[0] - 1.0) * float(torch.rand(1, generator=g))
            kk = int(2 * round(3 * s) + 1)
            ax = torch.arange(kk, device=dev, dtype=xi.dtype) - kk // 2
            w = torch.exp(-(ax**2) / (2 * s * s))
            w = w / w.sum()
            xi = F.conv2d(F.pad(xi, (kk // 2,) * 4, mode="replicate"), w.view(1, 1, 1, kk).repeat(3, 1, 1, 1), groups=3)
            xi = F.conv2d(xi, w.view(1, 1, kk, 1).repeat(3, 1, 1, 1), groups=3)
        if float(torch.rand(1, generator=g)) < 0.5:  # tone curve
            gam = float(np.exp((2 * float(torch.rand(1, generator=g)) - 1) * np.log(8.0)))
            xi = xi.clamp(1e-4, 1) ** gam
        if float(torch.rand(1, generator=g)) < 0.5:  # brightness, saturating
            xi = xi + (2 * float(torch.rand(1, generator=g)) - 1) * 0.6
        xi = xi + torch.randn_like(xi) * 0.03 * float(torch.rand(1, generator=g))
        out[i] = xi[0].clamp(0, 1)
    return out


def dice_loss(logit, y):
    p = torch.sigmoid(logit)
    num = 2 * (p * y).sum((1, 2, 3)) + 1
    den = (p + y).sum((1, 2, 3)) + 1
    return (1 - num / den).mean()


def build(encoder, weights, classes=1):
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder,
        encoder_weights=None if weights in ("", "none") else weights,
        in_channels=3,
        classes=classes,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--steps", type=int, default=10**9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=0, help="data workers (0 = the container's CPUs - 1, at most 32)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--weights", default="imagenet")
    ap.add_argument(
        "--gen",
        default="gen",
        choices=sorted(GENS) + ["gridpts", "gridphase"],
        help="gen: page ink map; rowgen: the centre row's trace in a strip (row network); "
        "gridpts: 5 mm grid intersections in rendered photos (GPU only); "
        "gridphase: continuous 5 mm + 1 mm grid phase (cos/sin) per pixel (GPU only)",
    )
    ap.add_argument("--init", type=Path, default=None, help="state_dict to start from (e.g. the ink model's unet.pt)")
    ap.add_argument(
        "--render-frac",
        type=float,
        default=0.0,
        help="rowgen only: share of each batch rendered on the GPU by ecg-torch-renderer (hybrid/rendergen.py)",
    )
    ap.add_argument(
        "--real-cap",
        type=int,
        default=20000,
        help="real strips kept in memory (the most recent); the full Nov 20 set has ~50,000 (125 chunks of 400)",
    )
    ap.add_argument("--real-dir", default="", help="rowgen: directory where realstrips_build.py writes real strips")
    ap.add_argument(
        "--real-frac", type=float, default=0.0, help="share of each batch from real strips (once available)"
    )
    ap.add_argument(
        "--eik-dir",
        default="",
        help="rowgen: strips with exact labels from ecg-image-kit pages (hybrid/eikstrips_build.py)",
    )
    ap.add_argument("--eik-frac", type=float, default=0.0, help="share of each batch from --eik-dir")
    ap.add_argument("--eik-cap", type=int, default=60000)
    ap.add_argument(
        "--render-photo",
        type=float,
        default=0.0,
        help="rowgen + render-frac: share of the rendered pages that are photos brought back "
        "onto the flat page with their exact geometry (capture appearance, stage oracle)",
    )
    ap.add_argument(
        "--reuse", type=int, default=1, help="steps per generated batch (> 1: the extra steps see GPU-augmented copies)"
    )
    ap.add_argument("--val", type=int, default=256, help="fixed validation crops")
    ap.add_argument(
        "--heavy", type=float, default=0.0, help="share of each batch with severe capture degradations (heavy_aug)"
    )
    ap.add_argument(
        "--heavy-down-max",
        type=float,
        default=6.0,
        help="heavy_aug: largest down-and-up sampling factor (PM-ECG-ID 1/16 and 1/32 photos: ~12-24x at 10 px/mm)",
    )
    ap.add_argument(
        "--heavy-blur-max",
        type=float,
        default=5.0,
        help="heavy_aug: largest blur sigma, px at 10 px/mm (PM-ECG-ID blur 21-41: sigma ~4.5-9 px)",
    )
    ap.add_argument(
        "--xup",
        type=int,
        default=1,
        help="rowgen: horizontal stretch of the strips (2 = 20 px/mm across, 10 px/mm down); "
        "the strips are size x size*xup and the label has one height per stretched column",
    )
    ap.add_argument("--out", type=Path, default=Path("hybrid/out_gpu"))
    a = ap.parse_args()
    if a.xup > 1:
        if a.gen != "rowgen" or a.render_frac > 0:
            sys.exit("--xup needs --gen rowgen and no GPU-rendered strips (--render-frac 0)")
        rowgen.XUP[0] = a.xup
        os.environ["ROWGEN_XUP"] = str(a.xup)  # the spawned data workers re-import rowgen
    HEAVY_DOWN_MAX[0], HEAVY_BLUR_MAX[0] = a.heavy_down_max, a.heavy_blur_max
    a.out.mkdir(parents=True, exist_ok=True)
    if a.workers <= 0:
        a.workers = int(min(32, max(2, _cpus() - 1)))
    torch.set_num_threads(min(8, _cpus()))
    import cv2

    cv2.setNumThreads(1)  # the parent's OpenCV pool must not be inherited half-locked
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and os.environ.get("RUNPOD_POD_ID"):
        sys.exit("CUDA is not available on this GPU pod; refusing to train on the CPU")
    torch.backends.cudnn.benchmark = True
    PHASE = a.gen == "gridphase"
    net = build(a.encoder, a.weights, 9 if PHASE else 1)
    if not a.init and (a.out / "unet.pt").exists():  # pod restarted: resume from the last checkpoint
        a.init = a.out / "unet.pt"
        print("resuming after a restart", flush=True)
    if a.init and a.init.exists():
        print(
            "init from", a.init, net.load_state_dict(torch.load(a.init, map_location="cpu"), strict=False), flush=True
        )
    net = net.to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"device {dev} encoder {a.encoder} parameters {n_par} workers {a.workers}", flush=True)
    gp = None
    if a.gen in ("gridpts", "gridphase"):  # everything rendered on the GPU: no CPU data workers
        import gridgen

        GG = gridgen.GridPhase if PHASE else gridgen.GridPoints
        gp = GG(dev, size=a.size, pages=2)

        class _GPU:
            def __iter__(self):
                while True:
                    yield gp.batch(a.batch)

        dl = _GPU()
    else:
        dl = torch.utils.data.DataLoader(
            Stream(a.size, 1234, a.gen),
            batch_size=a.batch,
            num_workers=a.workers,
            persistent_workers=True,
            pin_memory=dev == "cuda",
            prefetch_factor=4,
            worker_init_fn=_worker_init,
            multiprocessing_context="spawn",
        )
    # fixed validation set (same crops every time)
    vr = np.random.default_rng(999)
    if gp is not None:
        gv = GG(dev, size=a.size, pages=2, seed=999)
        vb = [gv.batch(16) for _ in range(max(1, a.val // 16))]
        vx = torch.cat([b[0] for b in vb]).cpu()
        vy = torch.cat([b[1] for b in vb]).cpu()
        del gv
    else:
        val = [GENS[a.gen](vr, a.size) for _ in range(a.val)]
        vx = torch.stack([torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0 for im, _ in val])
        vy = torch.stack([torch.from_numpy(lb)[None] for _, lb in val])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    # row network: sparse signal label (<= 2 px per column) -> heavy positive weight, no Dice
    pos_w = torch.tensor(20.0 if a.gen in ("rowgen", "gridpts") else 3.0, device=dev)

    def lr_at(frac):
        if frac < 0.02:
            return a.lr * frac / 0.02
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - 0.02) / 0.98))) + 1e-6

    def validate():
        net.eval()
        tot = 0.0
        inter = 0.0
        uni = 0.0
        cerr = []
        e5s = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            for i in range(0, len(vx), 16):
                x, y = vx[i : i + 16].to(dev), vy[i : i + 16].to(dev)
                lg = net(x).float()
                if PHASE:  # position error in mm: 1 mm-refined and 5 mm-only
                    tot += float(gridgen.phase_loss(lg, y)) * len(x)
                    e1, e5 = gridgen.phase_error_mm(lg, y)
                    cerr.append(e1.cpu())
                    e5s.append(e5.cpu())
                    pc = (lg[:, 8:9] > 0).float()
                    yc_ = (y[:, 8:9] > 0.5).float()
                    inter += float((pc * yc_).sum())
                    uni += float(((pc + yc_) > 0).float().sum())
                    continue
                tot += float(F.binary_cross_entropy_with_logits(lg, y, pos_weight=pos_w)) * len(x)
                p = (torch.sigmoid(lg) > 0.5).float()
                yb = (y > 0.5).float()
                inter += float((p * yb).sum())
                uni += float(((p + yb) > 0).float().sum())
                if a.gen == "rowgen":  # height error per column (px, 10 px = 1 mm = 0.1 mV at 10 mm/mV)
                    pr = torch.sigmoid(lg)[:, 0]
                    yy = y[:, 0]
                    hh = torch.arange(pr.shape[1], device=pr.device, dtype=pr.dtype)[None, :, None]
                    # decode as at inference: centroid within +-3 px of each column's peak
                    k = pr.argmax(1, keepdim=True)
                    win = ((hh - k).abs() <= 3).to(pr.dtype)
                    cp = (pr * win * hh).sum(1) / (pr * win).sum(1).clamp_min(1e-6)
                    cy = (yy * hh).sum(1) / yy.sum(1).clamp_min(1e-6)
                    ok = (yy.sum(1) > 0.5) & (pr.amax(1) >= 0.3)
                    cerr.append((cp - cy).abs()[ok].float().cpu())
                if a.gen == "gridpts":  # node detection: matched within 2 px, sub-pixel error
                    from gridgen import peaks

                    pr = torch.sigmoid(lg)[:, 0]
                    for b in range(len(pr)):
                        P_ = peaks(pr[b])
                        G_ = peaks(y[b, 0], thr=0.5)
                        if len(G_) == 0:
                            continue
                        if len(P_) == 0:
                            cerr.append(torch.full((len(G_),), 99.0))
                            continue
                        d = torch.cdist(G_, P_).min(1).values
                        cerr.append(d.float().cpu())
        # real strips (Kaggle training pages, held-out chunks): the same column error, separately
        validate.real_err = validate.real_err90 = float("nan")
        validate.eik_err = validate.eik_err90 = float("nan")
        for name_, pool_ in (("real", real), ("eik", eik)):
            if a.gen == "rowgen" and pool_ is not None and pool_.val_jpg:
                rerr = []
                with torch.no_grad():
                    for i in range(0, min(256, len(pool_.val_jpg)), 16):
                        got = [
                            RealPool.decode(j, h) for j, h in zip(pool_.val_jpg[i : i + 16], pool_.val_h[i : i + 16])
                        ]
                        xr = torch.stack([g[0] for g in got]).to(dev)
                        yr = torch.stack([g[1] for g in got]).to(dev)
                        with torch.autocast(dev, enabled=dev == "cuda"):
                            pr = torch.sigmoid(net(xr).float())[:, 0]
                        yy = yr[:, 0]
                        hh = torch.arange(pr.shape[1], device=pr.device, dtype=pr.dtype)[None, :, None]
                        k = pr.argmax(1, keepdim=True)
                        win = ((hh - k).abs() <= 3).to(pr.dtype)
                        cp = (pr * win * hh).sum(1) / (pr * win).sum(1).clamp_min(1e-6)
                        cy = (yy * hh).sum(1) / yy.sum(1).clamp_min(1e-6)
                        ok = (yy.sum(1) > 0.5) & (pr.amax(1) >= 0.3)
                        rerr.append((cp - cy).abs()[ok].float().cpu())
                re_ = torch.cat(rerr) if rerr else torch.zeros(0)
                if re_.numel():
                    setattr(validate, f"{name_}_err", float(re_.median()))
                    setattr(validate, f"{name_}_err90", float(re_.quantile(0.9)))
        net.train()
        ce = torch.cat(cerr) if cerr else torch.zeros(0)
        e5_ = torch.cat(e5s) if e5s else torch.zeros(0)
        validate.col_err = float(ce.median()) if ce.numel() else float("nan")
        validate.col_err90 = float(ce.float().quantile(0.9)) if ce.numel() else float("nan")
        validate.e5 = float(e5_.median()) if e5_.numel() else float("nan")
        return tot / len(vx), inter / max(uni, 1.0)

    def export(tag=""):
        net.eval()
        m = net.float().cpu()
        dummy = torch.zeros(1, 3, 256, 256)
        torch.onnx.export(
            m,
            dummy,
            a.out / f"trace_seg{tag}.onnx",
            input_names=["x"],
            output_names=["logit"],
            dynamic_axes={"x": {0: "n", 2: "h", 3: "w"}, "logit": {0: "n", 2: "h", 3: "w"}},
            opset_version=17,
            dynamo=False,
        )
        net.to(dev).train()

    rs = None
    if a.render_frac > 0 and a.gen == "rowgen":
        try:
            from rendergen import TorchStrips

            rs = TorchStrips(dev, size=a.size, pages=2, photo_frac=a.render_photo)
            print("GPU-rendered strips:", a.render_frac, "of each batch,", a.render_photo, "of them photos", flush=True)
            if a.render_photo > 0:  # validation also on rectified photos (fixed seed): half of the set
                tv = TorchStrips(dev, size=a.size, pages=2, seed=999, photo_frac=1.0)
                got = [tv.batch(16) for _ in range(max(1, len(vx) // 32))]
                got = [g for g in got if g is not None]
                if got:
                    vx = torch.cat([vx] + [g[0].cpu() for g in got])
                    vy = torch.cat([vy] + [g[1].cpu() for g in got])
                    print(
                        "validation:",
                        len(vx),
                        "strips, of them rendered photos",
                        sum(len(g[0]) for g in got),
                        flush=True,
                    )
                del tv
        except Exception as e:  # noqa: BLE001
            print("ecg-torch-renderer not available, CPU strips only:", e, flush=True)
    t_render = 0.0
    real = RealPool(a.real_dir, cap=a.real_cap) if (a.real_dir and a.real_frac > 0) else None
    eik = RealPool(a.eik_dir, cap=a.eik_cap) if (a.eik_dir and a.eik_frac > 0) else None
    t0 = time.time()
    log = []
    it = iter(dl)
    best = None
    t_wait = 0.0
    g_aug = torch.Generator().manual_seed(7)
    for step in range(1, a.steps + 1):
        frac = max(step / a.steps, (time.time() - t0) / (a.minutes * 60))
        for g in opt.param_groups:
            g["lr"] = lr_at(frac)
        if (step - 1) % a.reuse == 0:
            tw = time.time()
            xb, yb = next(it)
            t_wait += time.time() - tw
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            if rs is not None:  # replace part of the batch with GPU-rendered pages' strips
                tr = time.time()
                n_r = int(round(a.render_frac * len(xb)))
                got = rs.batch(n_r) if n_r else None
                if got is not None:
                    xr, yr = got
                    xb = xb.clone()
                    yb = yb.clone()
                    xb[:n_r] = render_aug(xr, g_aug)
                    yb[:n_r] = yr
                t_render += time.time() - tr
            if real is not None:  # replace the end of the batch with real strips (Kaggle training pages)
                if step % 200 == 1:
                    nr = real.refresh()
                    if step % 2000 == 1:
                        print(f"real strips in memory: {nr} (validation {len(real.val_jpg)})", flush=True)
                n_q = int(round(a.real_frac * len(xb)))
                got = real.batch(n_q)
                if got is not None:
                    xq, yq = got
                    xb = xb.clone()
                    yb = yb.clone()
                    xb[-n_q:] = xq.to(dev)
                    yb[-n_q:] = yq.to(dev)
            if eik is not None:  # strips of ecg-image-kit pages, exact labels: just before the real ones
                if step % 200 == 1:
                    ne = eik.refresh()
                    if step % 2000 == 1:
                        print(f"ecg-image-kit strips in memory: {ne}", flush=True)
                n_q = int(round(a.real_frac * len(xb))) if real is not None else 0
                n_e = int(round(a.eik_frac * len(xb)))
                got = eik.batch(n_e) if n_e else None
                if got is not None:
                    xe, ye = got
                    xb = xb.clone()
                    yb = yb.clone()
                    xb[len(xb) - n_q - n_e : len(xb) - n_q] = xe.to(dev)
                    yb[len(xb) - n_q - n_e : len(xb) - n_q] = ye.to(dev)
            x, y = xb, yb
        elif PHASE:  # photometric changes only: the targets are paper coordinates
            n_ = len(xb)
            x = (
                xb * torch.empty(n_, 1, 1, 1, device=dev).uniform_(0.7, 1.2)
                + torch.empty(n_, 3, 1, 1, device=dev).uniform_(-0.1, 0.1)
                + torch.randn_like(xb) * 0.02
            ).clamp(0, 1)
            y = yb
        else:
            x, y = gpu_aug(xb, yb, g_aug, rot=a.gen != "rowgen")
        if a.heavy > 0 and not PHASE:
            x = heavy_aug(x, g_aug, a.heavy)
        with torch.autocast(dev, enabled=dev == "cuda"):
            logit = net(x)
        logit = logit.float()
        if PHASE:
            loss = gridgen.phase_loss(logit, y)
        else:
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
        if not PHASE and a.gen not in ("rowgen", "gridpts"):
            loss = loss + dice_loss(logit, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 100 == 0:
            el = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
            # data wait share: near 100% means the GPU is starved by the CPU crop generator
            print(
                f"step {step} loss {float(loss):.4f} lr {lr_at(frac):.2e} {el / step:.3f} s/step "
                f"data wait {100 * t_wait / el:.0f}% render {100 * t_render / el:.0f}% gpu mem {mem:.1f} GB "
                f"cpus {_cpus()}",
                flush=True,
            )
        if step % 2000 == 0 or frac >= 1.0:
            vl, iou = validate()
            log.append(
                dict(
                    step=step,
                    loss=float(loss),
                    val_loss=vl,
                    val_iou=iou,
                    col_err=validate.col_err,
                    col_err90=validate.col_err90,
                    err5_mm=getattr(validate, "e5", None),
                    sec=round(time.time() - t0, 1),
                )
            )
            print(
                f"VAL step {step} val_loss {vl:.4f} IoU {iou:.4f} col_err median {validate.col_err:.2f} px "
                f"p90 {validate.col_err90:.2f} px"
                + (f" (mm; 5 mm-only median {validate.e5:.3f} mm)" if PHASE else "")
                + (
                    f" | real strips median {validate.real_err:.2f} px p90 {validate.real_err90:.2f} px"
                    if np.isfinite(getattr(validate, "real_err", float("nan")))
                    else ""
                )
                + (
                    f" | ecg-image-kit strips median {validate.eik_err:.2f} px p90 {validate.eik_err90:.2f} px"
                    if np.isfinite(getattr(validate, "eik_err", float("nan")))
                    else ""
                ),
                flush=True,
            )
            (a.out / "train_log.json").write_text(json.dumps(log))
            torch.save(net.state_dict(), a.out / "unet.pt")
            # keep the checkpoint that reads the trace best (column error in px, real strips when
            # there are any), not the one with the best mask IoU: the IoU rewards the mask, the
            # signal is read from the column positions
            rerr = getattr(validate, "real_err", float("nan"))
            if PHASE:
                score = -np.nan_to_num(validate.e5, nan=9.0) - np.nan_to_num(validate.col_err, nan=9.0)
            elif SELECT_BY_IOU[0]:
                score = iou
            else:
                score = -(rerr if np.isfinite(rerr) else validate.col_err) - 0.25 * np.nan_to_num(
                    validate.col_err90, nan=9.0
                )
            if best is None or score > best:
                best = score
                torch.save(net.state_dict(), a.out / "unet_best.pt")
        if frac >= 1.0:
            print("time limit", flush=True)
            break
    torch.save(net.state_dict(), a.out / "unet.pt")
    export()
    (a.out / "meta.json").write_text(
        json.dumps(
            dict(
                encoder=a.encoder,
                parameters=n_par,
                steps=step,
                best_val_iou=best,
                size=a.size,
                batch=a.batch,
                reuse=a.reuse,
                gen=a.gen,
                xup=a.xup,
            )
        )
    )
    print("ok", a.out / "trace_seg.onnx", flush=True)


if __name__ == "__main__":
    main()
