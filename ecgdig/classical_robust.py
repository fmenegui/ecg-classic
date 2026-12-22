"""Opt-in recovery using only the classical reader, including for selection."""

import numpy as np

from .digitize import Config
from .robust import _read, _settings, choose, eligible_clock, estimate_offsets, needs_retry, retime

# The second geometry replaces the whole reading, so it must be needed twice over: the first reading
# is poor and the paper is measurably bent. Chosen on the paired whole-database runs of Dec 13
# (docs/experiments-log.md section 22); the gain is flat for 0.80-0.90 and 1.6-2.5 mm.
GOOD_READING = 0.85  # mean quality of the leads from which the first reading is kept
MIN_BEND_MM = 2.0  # RMS displacement of the lattice correction below which the paper counts as flat


def mean_lead_quality(page):
    """Mean of the reader's own score per lead (ecgdig/quality.py). 0 when the page has none."""
    leads = ((page.get("quality") or {}).get("leads")) or {}
    scores = [float(v.get("score") or 0.0) for v in leads.values() if isinstance(v, dict)]
    return float(np.mean(scores)) if scores else 0.0


def bent(page):
    """The correction applied by the second reading is large enough to be a real deformation."""
    amplitude = page["diag"]["grid_res_cell_mm"]
    return amplitude is not None and bool(np.isfinite(amplitude)) and amplitude >= MIN_BEND_MM


def digitize_classical_robust(image, guard=True):
    """Read a page without neural models. Return raw and optionally retimed signals.

    The initial pass keeps the standard synthesis fit. A weak grid triggers the
    same classical retry as in the hybrid method, with synthesis off. No page
    selector or network is needed. Use separate processes for concurrent calls.

    guard: skip the retry when the first reading is already good, and refuse it when
    the measured deformation is small. False restores the behaviour of a3cc330.
    """
    with _settings():
        base, p = _read(image, Config())
        alternative = None
        errors = []
        weak_grid = needs_retry(p["diag"]["grid_res_cell_mm"])
        good = guard and mean_lead_quality(p) >= GOOD_READING
        lattice_attempted = weak_grid and not good
        if lattice_attempted:
            try:
                candidate, alternative = _read(image, Config(nonrigid="lattice", synth=False, page_select=False))
            except (RuntimeError, ValueError, MemoryError) as exc:
                errors.append(str(exc))
        flat = guard and alternative is not None and not bent(alternative)
        key = "original" if flat else choose(p, alternative)
        out = candidate if key == "classic" else base
        offsets = None
        if key == "original" and eligible_clock(p["diag"], p["layout"], "classical"):
            offsets = estimate_offsets(base["time_record"], base["layout"])
        out["signals_timed"] = retime(out["signals"], out["leads"], out["layout"], offsets)
        out["recovery"] = dict(
            chosen=key,
            offset_pixels=offsets,
            lattice_attempted=lattice_attempted,
            errors=errors,
            guard="good_reading" if weak_grid and good else "flat_paper" if flat else None,
        )
        return out
