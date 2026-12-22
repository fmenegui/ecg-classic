"""Classical recovery must work without models, external annotations or an ONNX runtime."""

import numpy as np
import pytest

from ecgdig import classical_robust as reader


def fake(cfg, residual, support=None):
    assert cfg.layout == "auto"
    assert not any(v for k, v in vars(cfg).items() if k.endswith("_model"))
    assert not cfg.restore and not cfg.page_selector
    assert cfg.synth == (cfg.nonrigid == "cell")
    diag = dict(parts={}, grid_res_cell_mm=residual, duration=10, pulses=3, duration_assumed=False, support=support)
    clock = dict(x=100, layout="6x2", n=6, rot="None", xe=[117.5] * 6, weak=[100] * 6, xl=[], width=2499.5, cuts=None)
    signals = np.full((1, 5000), np.nan)
    signals[0, :2500] = np.arange(2500) + (100 if support else 0)
    return dict(signals=signals, layout="6x2", leads=["I"], time_record=clock), dict(
        layout="6x2", diag=diag, quality={"score": 0.8}
    )


def test_classical_clock_needs_no_page_network(monkeypatch):
    calls = []

    def read(image, cfg):
        calls.append(cfg.nonrigid)
        return fake(cfg, 0.1)

    monkeypatch.setattr(reader, "_read", read)
    r = reader.digitize_classical_robust("synthetic")
    assert calls == ["cell"]
    assert r["recovery"]["offset_pixels"] == [17.5, 17.5]
    assert r["signals"][0, 0] == 0 and r["signals_timed"][0, 0] == 35
    assert np.isnan(r["signals_timed"][0, 2465:]).all()


@pytest.mark.parametrize("failure", [False, True])
def test_classical_retry_without_networks(monkeypatch, failure):
    calls = []

    def read(image, cfg):
        calls.append(cfg.nonrigid)
        if cfg.nonrigid == "cell":
            return fake(cfg, None)
        if failure:
            raise ValueError("No grid")
        return fake(cfg, 2.25, [0.02, 0.45])

    monkeypatch.setattr(reader, "_read", read)
    r = reader.digitize_classical_robust("synthetic")
    assert calls == ["cell", "lattice"]
    assert r["recovery"]["chosen"] == ("original" if failure else "classic")
    assert r["recovery"]["errors"] == (["No grid"] if failure else [])
    assert r["recovery"]["offset_pixels"] is None
    assert r["signals"][0, 0] == (0 if failure else 100)
    assert np.array_equal(r["signals"], r["signals_timed"], equal_nan=True)


@pytest.mark.parametrize(
    "scores, amplitude, guard, calls, chosen, reason",
    [
        ([0.9, 0.82], 3.0, True, ["cell"], "original", "good_reading"),  # mean 0.86: no second reading
        ([0.9, 0.82], 3.0, False, ["cell", "lattice"], "classic", None),
        ([0.9, 0.70], 3.0, True, ["cell", "lattice"], "classic", None),
        ([0.9, 0.70], 1.99, True, ["cell", "lattice"], "original", "flat_paper"),
        ([0.9, 0.70], 1.99, False, ["cell", "lattice"], "classic", None),
        ([0.9, 0.70], None, True, ["cell", "lattice"], "original", "flat_paper"),
        ([], 2.0, True, ["cell", "lattice"], "classic", None),  # a page without scores is not a good one
    ],
)
def test_guard(monkeypatch, scores, amplitude, guard, calls, chosen, reason):
    seen = []

    def read(image, cfg):
        seen.append(cfg.nonrigid)
        second = cfg.nonrigid == "lattice"
        r, p = fake(cfg, amplitude if second else None, [0.02, 0.45] if second else None)
        p["quality"]["leads"] = {str(i): {"score": v} for i, v in enumerate(scores)}
        return r, p

    monkeypatch.setattr(reader, "_read", read)
    r = reader.digitize_classical_robust("synthetic", guard=guard)
    assert seen == calls
    assert (r["recovery"]["chosen"], r["recovery"]["guard"]) == (chosen, reason)
    assert r["signals"][0, 0] == (100 if chosen == "classic" else 0)
