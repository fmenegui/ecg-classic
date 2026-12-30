# ecgdig | ECG image digitization in Python

Recover 12-lead ECG signals in millivolts from a phone photo or scan of a paper electrocardiogram.
The classical ECG digitizer runs on a CPU without trained weights or a device template.
It detects common layouts such as 3×4, 6×2 and 12×1, rhythm strips and Cabrera order.
Convert PDF pages to images before processing them.

[Browser demo](https://fmenegui.com/ecg-classic/) ·
[Documentation and examples](https://github.com/fmenegui/ecg-classic#quick-start) ·
[Benchmarks](https://github.com/fmenegui/ecg-classic#benchmarks) ·
[Citation](https://github.com/fmenegui/ecg-classic#citation)

## Try a synthetic ECG

Use Python 3.10 or later.

```bash
python -m pip install ecgdig
python -m ecgdig.synth example 1 light 3x4+1
ecgdig example/ecg_000.png -o out
```

Inspect `out_debug.jpg` to compare the recovered trace with the page. The CSV contains time
in seconds and voltages in mV. The JSON file records the layout and quality estimates.

```python
from ecgdig import digitize

result = digitize("example/ecg_000.png")
print(result["layout"], result["fs"], result["quality"].get("score"))
signals = result["signals"]
```

The default sampling rate is 500 Hz. Some pages print only a short segment of each lead.
Samples outside a lead's printed interval can be missing (`NaN`).

For the optional hybrid reader, install `ecgdig[hybrid]` and follow the
[model download instructions](https://github.com/fmenegui/ecg-classic#hybrid-reader).
Weights are distributed separately.

**For research use.** Check lead identity, calibration, timing and trace quality against the original.
Overlapping lines, folds, severe blur and an obscured grid can cause errors.
See [limitations](https://github.com/fmenegui/ecg-classic#known-limitations) and
[license and attribution](https://github.com/fmenegui/ecg-classic#license).
