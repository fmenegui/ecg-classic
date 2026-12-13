"""Opt-in recovery using only the classical reader, including for selection."""

from .digitize import Config
from .robust import _read, _settings, choose, eligible_clock, estimate_offsets, needs_retry, retime


def digitize_classical_robust(image):
    """Read a page without neural models. Return raw and optionally retimed signals.

    The initial pass keeps the standard synthesis fit. A weak grid triggers the
    same classical retry as in the hybrid method, with synthesis off. No page
    selector or network is needed. Use separate processes for concurrent calls.
    """
    with _settings():
        base, p = _read(image, Config())
        alternative = None
        errors = []
        lattice_attempted = needs_retry(p["diag"]["grid_res_cell_mm"])
        if lattice_attempted:
            try:
                candidate, alternative = _read(image, Config(nonrigid="lattice", synth=False, page_select=False))
            except (RuntimeError, ValueError, MemoryError) as exc:
                errors.append(str(exc))
        key = choose(p, alternative)
        out = candidate if key == "classic" else base
        offsets = None
        if key == "original" and eligible_clock(p["diag"], p["layout"], "classical"):
            offsets = estimate_offsets(base["time_record"], base["layout"])
        out["signals_timed"] = retime(out["signals"], out["leads"], out["layout"], offsets)
        out["recovery"] = dict(chosen=key, offset_pixels=offsets, lattice_attempted=lattice_attempted, errors=errors)
        return out
