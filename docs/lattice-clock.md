# Experimental recovery of bent grids and uncertain lead times

The standard reader remains the default. The new entry point accepts a local image path
or an OpenCV BGR image and the two existing ONNX models.

```python
from ecgdig.robust import digitize_robust

result = digitize_robust(
    "photo.jpg",
    row_model="models/row/trace_seg.onnx",
    page_model="models/page/page_best.onnx",
)
print(result["layout"], result["leads"], result["recovery"])
raw = result["signals"]
timed = result["signals_timed"]
```

Both matrices have one row per entry in `leads`. Values are in mV. Use `fs` for the
sample rate. Preserve NaNs as missing data. The timed output is a separate estimate,
which may have fewer valid samples along a column edge. At 25 mm/s and 10 px/mm,
multiply offsets in pixels by 4 for milliseconds. The integer shift is rounded at 500 Hz.
A positive shift reads later samples into earlier output positions. Neither a
patient identifier nor a reference waveform enters the decision.

## What runs

1. Run the existing hybrid reader with dense grid recovery, paired pulses and time margin.
2. If cell residual is unavailable or above 0.44 mm, try a second geometry. Demodulate
   the horizontal and vertical grid at 1 mm and 5 mm. Integrate local phase differences
   by weighted least squares. Use the coarse grid to resolve integer cycles and the
   fine grid to localize each line. Invert the displacement, smooth regions with
   implausible distortion and check the sampled Jacobian. Require increased local grid
   support. Fall back to cell correction when support is insufficient.
3. Read this new geometry classically first. Retry with both networks for uncertain
   readings. Select by grid support, internal quality, pulse count, layout evidence
   and limb consistency. The retry uses synthesis disabled. It is a combined algorithm
   change. A direct ablation of only the geometry is a separate experiment.
4. On eligible baseline readings with a reliable grid, use repeated right edges and
   calibration or cut evidence to estimate horizontal offsets. Abstain on ambiguous
   rows. Only the default 10-second, 25 mm/s, 500 Hz geometry is supported by the
   offset model. A long rhythm strip can coexist with a short lead.

For geometry alone, pass `Config(nonrigid="lattice")` to the standard `digitize` API.
Each additional pass costs time and RAM. Use separate processes for concurrent
requests because the switch settings are process-global. A single worker is the
conservative option on memory-limited machines. Some curved pages can still be
misread, especially layouts with missing rows or strong creases.

## Checks

```sh
python -m pytest -q tests/test_lattice.py tests/test_grid_retry.py tests/test_digitize_units.py tests/test_synthetic.py tests/test_registration.py tests/test_flags.py
```

Evaluate waveform fidelity and timing separately. Alignment against a reference can
hide clock errors. Include failed leads and report coverage plus the number of
recordings that get worse. Repeated views of one record belong in the same split.
