# ecgdig classical: reading a paper ECG with no trained model

| Write-up | Date | Code described | Status |
|---|---|---|---|
| v1.3 | 2026-11-29 | commit `1361c96` (branch `r4` = `main`) | current |

> **TL;DR.** A picture of a paper ECG (scan, PDF raster or phone photo) goes in; 12 leads in mV at
> 500 Hz come out, with the layout, paper speed and gain found on the image. Every stage is
> classical computer vision, dynamic programming or physiology: the grid is a 2D periodic signal
> whose phase rectifies the page, the layout is a hypothesis verified by the leads it implies, and
> each trace is a Viterbi path through the ink. No template of any device is assumed, so it reads
> pages that template readers (the Kaggle winners) cannot read at all.

![pipeline](figures/c1_pipeline.png)

*The 14 stages, with what each one does to a synthetic phone photo (exact ground truth, made by
`ecgdig.synth`; no benchmark image is published here).*

---

## 1. The problem and why "classical"

A 12-lead ECG printout puts 10 s of 12 signals on a millimetre grid: 25 mm per second across,
10 mm per millivolt up. The usual pages are 3x4 (four columns of 2.5 s, three rows) with one or more
10 s rhythm strips, 6x2, 12x1, 6- and 3-strip pages, the Cabrera order, split gain (limb 10,
precordial 5 mm/mV). Phones add perspective, curvature, shadows, blur and JPEG; scanners add
moiré, colour shifts and low resolution.

The 2025-26 PhysioNet/Kaggle challenge was won by networks that map every page onto *one* reference
sheet (the ecg-image-kit default page): a fixed 44 x 57 lattice, four fixed baselines, 79 px/mV. They
reach 23 dB on that sheet and 0 dB on almost anything else (section 9). The classical reader is the
other end: slower and less precise on the Kaggle sheet, but it assumes nothing about the device. It
is also the skeleton of the hybrid reader ([`hybrid.md`](hybrid.md)), which swaps single stages for
networks.

## 2. Walk-through

![walkthrough](figures/c2_walkthrough.png)

The same page through the main stages: (a) input, (b) paper and grid period, (c) the page
rectified at 10 px/mm, (d) the ink map with the grid removed, (e) the binary map with the rows,
the 1 mV pulses and the time origin, (f) the traced centre lines.

## 3. Geometry: the grid is the ruler

**Paper.** A scan test (border as bright as the centre) or GrabCut with the border as background and
a convex hull; paper-coloured border pixels are kept out of the background seeds, Otsu on the
background colour when GrabCut leaks, and a crop to the sheet when it fills less than 30% of the
frame.

**Scale and skew.** The grid period comes from block autocorrelation of a "grid map" (grid colour,
ink clamped), with checks that tell 1 mm from 5 mm lines and harmonics; the angle from the variance
of the projections. A scale the grid cannot give (blank or dotted grids) falls back to the sheet.

![rectification](figures/c3_rectification.png)

**Rectification.** In overlapping tiles the Fourier peaks of the grid give a phase per tile:
where that tile sits on the lattice, modulo one cell. Quality-guided 2D unwrapping, seeded in the
largest good region, turns the phases into correspondences; RANSAC fits the homography.

**Non-flat paper.** The phase residual after the homography is fitted by a cubic polynomial (curved
paper), then by a local field on 5 mm cells (creases), shrunk by its own noise (Wiener). Finally every
major (5 mm) and minor (1 mm) line is located one by one, with the trace masked out by colour, and
the page is warped so that the lines fall on the lattice.

## 4. Ink and structure

**Grid removal.** A transmittance model: the observed pixel is the paper times the ink times the
grid. The grid is a periodic template (local median over a 25 mm neighbourhood) plus a residual per
straight row and column; dividing it out leaves the ink. Dark grids (black-and-white scans) are
reached down to the line.

**Binarization.** Otsu on thin structures only, hysteresis above the measured grid leakage, a local
contrast boost per 5 cm block, then removal of leftover straight grid pieces and of one-sided long
vertical lines (the grid border).

**Columns and rows.** Columns from blank gaps (labels allowed inside the gap), from equal-width
hypotheses, or from baseline tracks that end and start where the columns change; a column with its
own row heights is moved to stacked rows. Rows are peaks of horizontal coverage filtered by "looks
like a trace", rows from the calibration pulses, and a common rhythm between rows (simultaneous QRS)
that drops headers, rulers and frames. QR codes and footer rows are ignored.

![layout](figures/c5_layout.png)

**Layout as hypothesis and verification.** Every layout of the library is fitted to the rows and
columns found. Its score adds: a classical OCR of the lead names (template matching with TrueType
fonts), the boundary marks between columns, the **Einthoven and Goldberger closure** of the limb
leads it implies (I − II + III = 0, aVR + aVL + aVF = 0 hold only for the right assignment),
agreement of the leads printed twice, and a library prior. The confidence is the margin to the
runner-up; 0 vs 180 degrees is decided by the layout when pulses and labels do not. Outside the
library a "free" hypothesis builds the layout from the boundaries and the OCR.

**Speed and gain.** "NN mm/s" read on the page and checked by the QRS width and the RR interval;
the gain per row from the 1 mV pulse (a step pulse means split gain), snapped to standard values.

**Time origin.** Sub-pixel left and right edges of the rows vote for x₀, and each row's time map
follows its own edges. Until Nov 29 a beat registration across rows then corrected a residual shear
from the QRS instants of a quick trace. That instant differs between leads by morphology (R upstroke
in one lead, S downstroke in another), and on real pages the registration added a shear instead of
removing one (LITFL 0002: 24 ms and 32 ms between rows whose starts agree within 1 px). It is now
off by default (`Config.row_register=False`; section 8 has the paired runs).

## 5. The trace

![tracking](figures/c4_tracking.png)

**Tracking.** For each lead, every column of the binary map is a list of ink runs. A Viterbi path
picks one per column with costs for: continuity in y, a saturated prior towards the row's baseline,
a penalty for flat stretches on another lead's baseline (crossing leads), rigid translation of steep
strokes (a QRS translating as a whole pays no edge continuity), bridges over weak ink, and a failure
state.

**Centre line.** The pen is elliptical: the top edge of a stroke is the trace shifted up by the
pen's half-height, the bottom edge shifted down. A morphological inversion (opening of the top edge,
closing of the bottom edge) recovers the centre; on thin traces an analysis-by-synthesis fit
(Gaussian pen + blur estimated on the image) refines it.

## 6. Consistency

![fusion](figures/c6_fusion.png)

**Fusion.** Leads printed twice (rhythm strips) are merged by a confidence-weighted mean. The limb
leads are then projected by least squares onto I − II + III = 0 and aVR + aVL + aVF = 0, each
sample weighted by how well it was seen, so occluded samples absorb the correction.

**Quality.** A per-lead and per-page score without ground truth (coverage, beat synchrony with the
other leads, repeatability of the beats, jumps, closure residual) is returned with the signals.

![signals](figures/c7_signals.png)

*Digitized (orange) against the ground truth (black) on the example photo.*

## 7. Results

Metrics: **PM SNR** = PMcardio's metric on PM-ECG-ID (per lead, small time alignment, offset
removed; a missing or less than half-covered lead counts 0 dB). **Kaggle** = the competition's metric
(mean of linear image SNRs, then dB). Coverage is given for every number.

| Benchmark | ecgdig classical | Coverage | Reference |
|---|---|---|---|
| PM-ECG-ID whole database, PM SNR | 8.51 dB, PCC 0.686, 13.6% leads failed (Nov 16) | 6,000 of 6,000 ECGs | PMcardio 14.48 dB (60-subset mean of its paper) |
| PM-ECG-ID development set (5 per scenario) | 9.41 dB, 13.2% leads failed (Nov 26) | 300 of 6,000 (5%) | Open-ECG-Digitizer 4.41 dB, 24.7% failed |
| Kaggle training images, official metric | 17.58 dB | 8,352 of 8,793 (95%) | |
| Kaggle hidden test (late submission) | 13.03 private / 12.67 public | ~1,000 hidden images | 1st place 23.33 private (the same hidden images) |
| Probe pages (15 variants x 20 PTB-XL records) | 21.04 dB mean | 300 of 300 read | 2nd place 6.62, 3rd 5.26, Open-ECG-Digitizer 10.83 |

Local Kaggle numbers are on the training images and are **not** comparable with the leaders'
private score, which is on other images (they lost ~4 dB between their own CV and the private set).

## 8. What generality buys, and what it costs

![probe](figures/c8_probe_pages.png)

The probe pages change one thing at a time on 20 PTB-XL records (fold 10, none in PM-ECG-ID). On the
Kaggle generator's own sheet (E0) the template readers win by 3-5 dB (27-30 dB vs 25): trace
precision. Any change of template breaks them completely: no lead names, a blue grid, another row
spacing or any layout but 3x4 + II. The classical reader stays at 19.7-25.7 dB on every variant but
one: ecg-image-kit's 6x2, where both columns show 0-5 s while our reader (and PM-ECG-ID's 6x2) takes
the second column as 5-10 s.

**Where it loses.** On PM-ECG-ID the 19 hardest scenarios (blur ≥ 21 px, resolution ≤ 1/16,
crumpled and bent photos) are where the reading of the trace itself fails, even with the right
layout. On the middle scenarios (opacity, brightness, padding, JPEG, perspective) 20-45% of the
pages get a wrong layout. The hybrid reader attacks both ([`hybrid.md`](hybrid.md)).

**Changes of Nov 28-29.**

| Change | PM dev | Kaggle dev | LITFL (no truth) | Status |
|---|---|---|---|---|
| beat registration across rows off | +0.35 dB (hybrid); whole database +0.26 on 3,283 ECGs (54.7%) | +0.07; whole set +0.03 on 3,510 images (39.9%) | Einthoven 0.307 → 0.286, Goldberger 0.512 → 0.483 | **default since Nov 29** |
| Wiener restoration of blurred pages, both readings kept | +0.16 dB (blur +0.91) | ±0 | | candidate |

## 9. Lessons

- The grid is the only trustworthy ruler; its phase is more precise than its lines.
- Structure first: a wrong layout costs far more than an imprecise trace (on PM-ECG-ID ~1.3 dB of the
  gap is structure alone).
- Physiology is a free verifier: Einthoven and Goldberger closure tell a right layout from a wrong
  one and expose a lead that left its trace.
- Every switch was measured on whole databases before becoming a default; the ones that did not
  hold were removed (Nov 28 clean-up).

## 10. Reproduce

```bash
pip install -e .
python -m ecgdig ecg.jpg -o out              # out.csv, out.json, out_debug.jpg
python -m pytest -q tests                    # regression
python solution-writeup/make_figures.py      # the figures of this write-up
```

Benchmarks: [`benchmarks/pmcardio`](../benchmarks/pmcardio/), [`benchmarks/physionet`](../benchmarks/physionet/),
[`benchmarks/litfl`](../benchmarks/litfl/), [`benchmarks/topsol`](../benchmarks/topsol/) (probe pages, other methods).
Every run: [`docs/experiments-log.md`](../docs/experiments-log.md).

## Tests and speed (v1.2)

`pytest tests` (275 tests, 89% line coverage) reads synthetic pages with exact ground truth under every `Config` switch, every library layout and real LITFL pages, runs the optional networks as tiny ONNX stand-ins, trains every network script for two CPU steps, runs the evaluators on fake databases, tests every optimised function against the original kept in `tests/reference.py`, and checks properties of the metrics and of the lead algebra with hypothesis. `tests/test_golden.py` stores the signals of 23 fixed cases, six of them read again with `threads=3`; a change meant to keep the results must keep their md5 (`ECGDIG_GOLDEN_EXACT=1`). Against 0.1.0 (commit `705fa48`), on 2 vCPU in the same run, the classical reading takes 134 s for 20 LITFL pages instead of 156 s (−14%): the orientation check reuses the evidence of the first reading, the tracker's transition cost is written out in its loop, the word classifier correlates all templates of one width at once, and pure stages repeated by the readings of one page (column alignment, label and speed OCR, paper mask, pulse search) are computed once per call (`ecgdig/scope.py`). `threads=2` fits the segments in parallel for another −16%. The signals are md5-identical on every page and on all 23 golden cases.

## Changelog

| Version | Date | Commit | Change |
|---|---|---|---|
| v1.0 | 2026-11-28 | `7baf9b1` | first write-up |
| v1.1 | 2026-11-29 | `76b68b8` | speed-ups with identical outputs; test suite with golden outputs ("Tests and speed"); registration-off whole-database numbers |
| v1.2 | 2026-11-29 | `c444256` | speed round 2 (per-call memo of repeated pure stages, `Config.threads`); 275 tests, 23 golden cases; timings against 0.1.0 in one run |
| v1.3 | 2026-11-29 | `1361c96` | new default: beat registration across rows off (`Config.row_register`); time-origin text, section 8 table and figures updated |
