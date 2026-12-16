"""Opt-in recovery for one complete exam, with pages in acquisition order."""

from pathlib import Path

import numpy as np

from .classical_robust import digitize_classical_robust
from .digitize import Config
from .robust import _read, _settings, digitize_robust

_SEQUENCES = {
    (4, "3x1-limb"): ("3x1-limb", "3x1-aug", "3x1-v13", "3x1-v46"),
    (2, "3x2-limb"): ("3x2-limb", "3x2-prec"),
    (2, "6x1-limb"): ("6x1-limb", "6x1-prec"),
}


def _retry_page(image, page, layout, expected_names=0):
    """Only the first pass decides whether to use the dewarped geometry."""
    first = page["recovery"]
    lattice = first["lattice_attempted"]
    cfg = Config(
        expected_names=expected_names,
        layout=layout,
        nonrigid="lattice" if lattice else "cell",
        synth=not lattice,
        page_select=False,
    )
    with _settings():
        try:
            r, _ = _read(image, cfg)
            if r["layout"] != layout or not np.isfinite(r["signals"]).any():
                raise ValueError("Ordered reread produced no matching trace")
        except (RuntimeError, ValueError, MemoryError) as exc:
            first["errors"].append(f"Ordered reread for {layout}: {exc}")
            return page
    r["signals_timed"] = r["signals"].copy()
    r["recovery"] = dict(
        chosen="ordered",
        offset_pixels=None,
        lattice_attempted=lattice,
        previous_layout=page["layout"],
        previous_choice=first["chosen"],
        errors=first["errors"].copy(),
    )
    return r


def digitize_exam(images, *, row_model=None, page_model=None, ordered=True, reliable=False):
    """Return one result per page, in input order.

    Supply a list of paths or OpenCV BGR arrays for ONE exam. Supply both
    model paths for hybrid operation, or neither for classical operation.
    Set ordered=False for incomplete or unordered sets, or nonstandard orders.
    Ordered recovery assumes the standard limb-first, precordial-last order
    for two or four pages. No filenames or reference labels enter selection.
    Set reliable=True for optional named coverage, calibration and clock
    checks in the hybrid reader. Use separate processes for concurrent calls.
    """
    if isinstance(images, (str, bytes, Path, np.ndarray)):
        raise TypeError("Pass a sequence of pages, even for one image")
    images = list(images)
    if not images:
        raise ValueError("An exam must include at least one page")
    if bool(row_model) != bool(page_model):
        raise ValueError("Supply both row_model and page_model, or neither")
    expected = max(1, 12 // len(images)) if reliable else 0
    if reliable and not row_model:
        raise ValueError("reliable=True requires both neural models")
    kw = dict(expected_names=expected) if expected else {}
    if row_model:
        pages = [digitize_robust(p, row_model=row_model, page_model=page_model, **kw) for p in images]
    else:
        pages = [digitize_classical_robust(p) for p in images]
    if ordered:
        sequence = _SEQUENCES.get((len(pages), pages[0]["layout"]), ())
        for i, expected in enumerate(sequence):
            if pages[i]["layout"] != expected:
                pages[i] = _retry_page(images[i], pages[i], expected, **kw)
    return pages
