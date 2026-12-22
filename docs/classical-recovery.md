# Run the classical reader with local grid recovery

```python
from ecgdig.classical_robust import digitize_classical_robust

result = digitize_classical_robust("photo.jpg")
print(result["recovery"], result["fs"], result["layout"])
for lead, raw, timed in zip(result["leads"], result["signals"], result["signals_timed"]):
    print(lead, len(raw), len(timed))
```

This optional entry point needs the classical dependencies only. It accepts a
local file or a BGR image. The normal reader remains available through
`ecgdig.digitize(image, Config())`. The recovery wrapper uses process-global
switches within a protected scope. Use separate processes for concurrent work.

The first pass enables the dense grid retry and paired calibration gap logic.
If the grid residual is missing or exceeds 0.44 mm, it tries the same
dual-period correction used by the hybrid reader. That second pass skips the
synthesis fit. The choice between original and corrected readings uses only
measurements from these two classical passes. The labels "original" and
"classic" correspond to the first and second passes respectively.

A guard (Dec 22) keeps the second pass to pages that need it. The pass is skipped
when the mean lead quality of the first reading is at least 0.85, and its result is
refused when the correction it applied is below 2 mm RMS. `result["recovery"]["guard"]`
says which rule acted (`good_reading`, `flat_paper` or `None`). Pass `guard=False` for the
behaviour evaluated on Dec 12-13. The hybrid recovery (`digitize_robust`) has no guard yet:
its first reading has other quality scores and needs its own paired run.

The returned signals are in mV. Use the raw matrix for scoring waveform fidelity
with external alignment. The timed matrix applies the optional offset inferred
from page edges. A positive offset in pixels corresponds to reading later samples
into earlier positions. At 25 mm/s each pixel of the rectified image is 4 ms.
The operation preserves NaN gaps and can lose values at boundaries.

The test suite includes a synthetic deformation with a known inverse, a blank
page, time alignment, classical selection and fallback when correction fails.

```sh
python -m pytest -q tests/test_lattice.py tests/test_classical_robust.py
```
