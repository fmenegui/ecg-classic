# LITFL: what goes wrong, page by page (Nov 28, 2026)

Every page as read by six digitizers, with the same checks: [`litfl-gallery/`](litfl-gallery/index.html) (Nov 29).

LITFL is 102 real ECG pages (scans and photos from the LITFL library) with a hand-reviewed
reference of the page structure (layout, rhythm strips, speed, gain) but **no signal truth**. The
benchmark (`benchmarks/litfl/run.py`) checks the structure against the reference and, since Nov 28,
the reading's own consistency (`benchmarks/litfl/crosslead.py`):

- **closure**: leads printed in one column are recorded at the same instants, so I − II + III = 0
  and aVR + aVL + aVF = 0 sample by sample. Measured on our readings *before* the Einthoven fusion
  (the fused output closes by construction); value = RMS of the residual / RMS of the trio.
- **bursts**: 0.2 s windows where the residual peaks above 0.3 mV and 40% of the trio's largest
  value; the lead whose slope collapses there is blamed (one closure alone cannot say which of
  three leads is wrong).
- **lag**: the shift of each lead (others fixed) that best closes its trio; a row read early or
  late leaves a biphasic residual at every QRS that the shift removes.
- **lost QRS**: a beat that the other leads of the column and the rhythm strip agree on, where
  this lead's slope stays below 30% of its own beats.

Runs: default (step-1 row network + page v3) 46154023600; the same without the row registration
(`reg_min_shift_mm=99`) 46154026278; per-image plots `<id>_cl.png` and 2000-px overlays
`<id>_hi.jpg` in their artifacts.

## The finding: the beat registration across rows shears the time axis

`digitize._register_rows` fits a shift and a scale per row from the QRS instants of a quick trace
of each row (all leads are simultaneous), smoothed linearly in the row height, and applies them
when the predicted shift exceeds 0.65 mm. The QRS instant differs between leads by morphology
(the steepest slope is the R upstroke in one lead and the S downstroke in another), and the fit
reads that as page shear.

- 0002: x0 per row 93.8 / 98.9 / 104.2 / 109.1 px while the row starts on the paper agree within
  1 px (96.4-97.5): I read 24 ms late, III 32 ms early, a biphasic residual at every QRS. Without
  the registration the limb closure goes 1.60 → 0.53.
- LITFL, all 102 pages, registration off: Einthoven 0.307 → 0.286, Goldberger 0.512 → 0.483,
  grid-II vs rhythm-II NRMSE 0.356 → 0.308, pages with a lead read ≥ 10 ms off its column 58 → 38
  (none created); layout 91.2 → 92.2% (0056 and 0070 regain their rhythm strip).
- With truth: PM dev (300 ECGs, 5%) **11.42 → 11.77 dB (+0.35)**, digital +0.84, perspective
  +0.72, phones +1.0 to +1.4, crumpled −0.37; Kaggle dev (540, 6.1%) 19.46 → 19.53, holdout
  18.97 → 18.97. Whole databases (PM 46164959692, Kaggle 46164962660; both stopped at the 6 h
  job limit): PM **+0.26 dB on 3,283 ECGs (54.7%)**, 56-scenario mean 11.83 → 12.01; Kaggle
  **+0.03 on 3,510 images (39.9%)**, holdout +0.02. Candidate default (owner's ok pending).

A registration that helps must use evidence that does not depend on morphology: the closure
itself (shift each row to minimise I − II + III and aVR + aVL + aVF and to match the rhythm
strip), or the column separators and row starts printed on the paper.

## Errors by kind (default run; a page can be in several)

| Kind | Pages | What it is |
|---|---|---|
| Structure (reference disagrees) | 15: 0003 0030 0056 0058 0065 0068 (layout + rhythm), 0007 0048 (gain), 0021 0070 (rhythm), 0033 0036 (layout), 0034 (speed), 0035 (speed + gain), 0090 (layout + gain) | 0003, 0030, 0058: rhythm strip not found (light or labelled strip); 0065: curved photographed page; 0068: pulse cut at the border; 0033 = 0090 (same page): 6x2 with giant ST elevation read as 3x4+3; 0036: five lead II strips (rows); 0034, 0035: very light trace and wide QRS push the speed to 50 mm/s; 0007, 0048: split or doubled gain |
| Closure broken at a column edge | 66 | The vertical column separator, the lead-switch transient or the calibration pulse enter the signal of all three leads of the column (0050: a 1.7 mV Goldberger spike at 2.5 s; 0074: the ink itself steps at the column end). The truth there is the lead's own trace; these marks should be cut, not read |
| Row read early or late | 26 (6 fixed by turning the registration off: 0002 0008 0018 0023 0059 0070) | The shear above; the other 20 keep a 10-50 ms lag either way: a per-column origin problem still to look at |
| Closure broken inside a column | 14 | Mostly real reading errors (a lead that left its trace, e.g. 0002 aVF, 0061 III) but also pacemaker spikes (0017: the device draws the pacing marks with a different height in each lead, which no closure can follow) |
| QRS missing in one lead | 49 (noisy) | Includes true losses (0007, 0035: light broken trace) and false alarms on near-isoelectric leads (0050 aVL) and paced pages |
| Overlapping traces | 0050, 0081 | Deep S waves of V2 cross V3's row; on 0081 V3 takes part of V2's trace (V3 min −2.34 mV against ~−1.95 measured on the image) |

## The same checks on other digitizers (same 102 pages)

| Method | Pages read | Leads per page | Limb closure (median) | Goldberger closure (median) |
|---|---|---|---|---|
| ecgdig default (before fusion) | 102 | 12.0 | 0.307 | 0.512 |
| ecgdig, no row registration | 102 | 12.0 | **0.286** | **0.483** |
| Open-ECG-Digitizer (own size) | 102 | 9.8 | 0.565 (72 pages with the trio) | 0.588 (65) |
| ECG-Digitiser (PhysioNet 2024 winner, pages scaled to 2200 x 1700) | 79 | 10.2 | 1.739 (26) | 1.738 (64) |

- Open-ECG-Digitizer matched a wrong layout on at least 9 pages (e.g. 0050 as precordial 3x2) and
  returns no trio on ~30 pages.
- ECG-Digitiser: at LITFL's own size (~1,200 px wide) its nnU-Net segments nothing on 97 of 102
  pages; scaled to its training size it reads 79, but its signals are unusable (one-sided values,
  e.g. I between −0.31 and 0 mV; correlation with our reading ~0.0 on every lead): the vertical
  baselines come from fixed ratios of the Challenge page (`Y_SHIFT_RATIO`). It segments every lead
  on ecg-image-kit pages, its training distribution. Like the Kaggle winners, it is a template
  reader.
- The closure needs all three leads of a trio, so the medians cover different pages for each
  method; on the 79 pages all four read: ecgdig 0.307 / 0.296 (no registration), Open-ECG-Digitizer
  0.496, ECG-Digitiser 1.739 (limb).

## Next

1. Whole-database pair for the registration off (running); if it holds, it becomes the default.
2. A closure-based row registration: per column, the row shifts that minimise the two closures and
   match the rhythm strip, bounded to ±60 ms, kept only when they reduce the residual clearly.
3. Cut the column separators and lead-switch marks (~5 px either side of each column edge) from
   the reading instead of tracing them.
4. Pacing spikes: detect them (narrow, same instant in every lead) and leave them out of the
   closure checks.
