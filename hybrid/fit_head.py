"""Train just the final convolution. Split by synthetic record, never by column."""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F


def col_targets(y):
    # Strip labels split a subpixel point over two adjacent pixels.
    h = y.shape[2]
    ax = torch.arange(h, device=y.device).view(1, 1, h, 1)
    keep = y.sum(2) > 0.5
    pos = (y * ax).sum(2) / y.sum(2).clamp_min(1e-5)
    # Extra weight around steep transitions, with no false peak across a gap.
    dy = F.pad(((pos[..., 1:] - pos[..., :-1]).abs() > 1.5) & keep[..., 1:] & keep[..., :-1], (0, 1))
    steep = F.max_pool1d(dy.float(), 7, stride=1, padding=3) > 0
    return keep, pos, steep & keep


def column_loss(logits, y):
    """Count low-confidence labeled columns in the loss including high slopes."""
    keep, pos, steep = col_targets(y)
    weights = 1.0 + steep.float() * 0.65
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=y.new_tensor(20.0), reduction="none")
    target = logits.gather(2, pos.round().long().clamp(0, y.shape[2] - 1).unsqueeze(2)).squeeze(2)
    missed = F.softplus(math.log(0.3 / 0.7) - target) * keep
    return ((bce.sum(2) / 20.0 + 0.22 * missed) * weights).mean()


def batch(paths):
    x, y = [], []
    for f in paths:
        with np.load(f) as z:
            x.append(z["feat"])
            y.append(z["lab"])
    return torch.from_numpy(np.stack(x)).float().to(memory_format=torch.channels_last), torch.from_numpy(
        np.stack(y)[:, None]
    ).float()


@torch.no_grad()
def assess(net, paths):
    rows = []
    for i in range(0, len(paths), 4):
        x, y = batch(paths[i : i + 4])
        z = net(x).sigmoid()
        truth, pos, steep = col_targets(y)
        conf, ix = z.max(2)
        ks = ix.unsqueeze(2) + torch.arange(-3, 4).view(1, 1, -1, 1)
        prob = z.gather(2, ks.clamp(0, y.shape[2] - 1)) * ((ks >= 0) & (ks < y.shape[2]))
        pred = (prob * ks).sum(2) / prob.sum(2).clamp_min(1e-6)
        err = (pred - pos).abs()
        rows.append(torch.stack([truth.float(), steep.float(), (conf >= 0.3).float(), err]).view(4, -1))
    val, steep, ok, e = torch.cat(rows, dim=1).numpy()
    val, steep, ok = val > 0, steep > 0, ok > 0
    # The fixed validation objective charges misses, false starts and localization
    # errors. A miss costs 8 pixels. An error over 8 pixels has the same cost.
    w = 1 + 0.65 * steep
    risk = (w * np.where(val, np.where(ok, e.clip(0, 8), 8.0), np.where(ok, 4.0, 0.0))).sum() / max(1, w[val].sum())
    return dict(
        cost=float(risk),
        columns=int(val.sum()),
        steep_columns=int(steep.sum()),
        miss=float((~ok[val]).mean()),
        steep_miss=float((~ok[steep]).mean()),
        over_3_or_missing=float((~ok | (e > 3))[val].mean()),
        false_on_blank=float(ok[~val].mean()),
        median=float(np.median(e[ok & val])),
        p90=float(np.percentile(e[ok & val], 90)),
    )


def fit(a):
    torch.set_num_threads(3)
    torch.manual_seed(3322)
    state = np.load(a.work / "start.npz")
    rng = np.random.default_rng(7553)
    net = torch.nn.Conv2d(16, 1, 3, padding=1)
    w, b = torch.from_numpy(state["w"]), torch.from_numpy(state["b"])
    net.load_state_dict(dict(weight=w, bias=b))
    net.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    train, dev, test = [sorted(a.work.glob(k + "-*.npz")) for k in ("train", "dev", "holdout")]
    assert [len(train), len(dev), len(test)] == [192, 32, 64]
    hist = [assess(net, dev)]
    best = hist[0]["cost"]
    cfg = None
    print("dev base", hist[0], flush=True)
    for ep in range(1, 7):
        rng.shuffle(train)
        for j in range(0, len(train), 8):
            x, y = batch(train[j : j + 8])
            loss = column_loss(net(x), y) + 0.1 * ((net.weight - w) ** 2).sum() + 0.1 * ((net.bias - b) ** 2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        metrics = assess(net, dev)
        hist.append(metrics)
        print("dev", ep, metrics, flush=True)
        if metrics["cost"] < best:
            best = metrics["cost"]
            cfg = dict(
                epoch=ep,
                base_sha256=str(state["model"]),
                dw=(net.weight - w).detach().flatten().tolist(),
                db=(net.bias - b).detach().flatten().tolist(),
            )
    if cfg is None:
        raise RuntimeError("No improvement on independent synthetic validation")
    a.adapter.write_text(json.dumps(cfg, indent=2) + "\n")
    out = dict(dev=hist, selected=cfg["epoch"])
    net.load_state_dict(dict(weight=w, bias=b))
    out["base_test"] = assess(net, test)
    net.load_state_dict(dict(weight=w + torch.tensor(cfg["dw"]).reshape_as(w), bias=b + torch.tensor(cfg["db"])))
    out["refit_test"] = assess(net, test)
    print(out["base_test"], out["refit_test"], flush=True)
    (a.work / "refit.json").write_text(json.dumps(out, indent=2))
