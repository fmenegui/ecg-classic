# ecgdig: generic ECG image digitizer

ecgdig turns a picture of a paper ECG (scan, rasterized PDF or phone photo) into 12-lead signals in
mV at 500 Hz, with the layout, paper speed and gain found on the image. It has two readers:

- **classical**: grid geometry, mathematical morphology, dynamic programming and physiological
  constraints; no trained model ([write-up](solution-writeup/classical.md));
- **hybrid** (the default when the models are given): the classical skeleton with a row network that
  reads each row strip at 20 px/mm, a page network for rows, columns and lead names, a photometric
  normalisation and "read twice, keep the better" choices ([write-up](solution-writeup/hybrid.md)).

No template of any device is assumed: the same code reads 3x4, 3x4+1/2/3, 6x2, 12x1, 6- and 3-strip
pages, Cabrera order and split gain, on any grid colour, with or without lead names.

![example](docs/example.png)

## Experimental grid and page recovery

On a [paired PM-ECG-ID subset of 90 recordings](docs/pm-grid-recovery.md), mean SNR rose
from 9.70 to 11.86 dB for the classical reader and from 11.74 to 13.98 dB for the hybrid
reader with ordered pages. These are development results for six scenarios. The broader
benchmarks below use the standard reader. Its defaults are unchanged.

```python
from ecgdig.exam import digitize_exam

pages = digitize_exam(
    ["page0.jpg", "page1.jpg"],
    row_model="models/row/trace_seg.onnx",
    page_model="models/page/page_best.onnx",
)
```

Pass one exam at a time. Omit both models for classical recovery. Use
`ordered=False` if the exam is incomplete or the page order is uncertain.
See the [reproduction guide](docs/pm-grid-recovery.md) for model downloads and scoring.

## Results (Nov 28, 2026)

| Benchmark | ecgdig hybrid (default) | ecgdig classical | Reference |
|---|---|---|---|
| [PM-ECG-ID](benchmarks/pmcardio/), whole database, PMcardio-style SNR | **11.42 dB**; 60-scenario mean 11.67 (3,763 of 6,000 ECGs, 62.7%) | 8.51 dB (6,000; Nov 16) | PMcardio 14.48 dB (60-subset mean of its paper) |
| PM-ECG-ID development set (5 ECGs per scenario) | 11.42 dB, 9.5% leads failed (300, 5%) | 9.41 dB, 13.2% (300) | Open-ECG-Digitizer 4.41 dB, 24.7% |
| [Kaggle](benchmarks/physionet/) training images, official metric | **19.56 dB**, holdout records 19.48 (6,588 of 8,793, 74.9%) | 17.58 dB (8,352, 95%) | leaders 22.6-23.3 dB on the hidden test (other images) |
| Kaggle hidden test, official late submission | **13.69 private** / 13.17 public | 13.03 / 12.67 | 1st place 23.33 private (same images) |
| Probe pages: 15 template variants x 20 PTB-XL records | 21.59 dB mean (Nov 22) | 21.04 dB | Kaggle 2nd place 6.62, 3rd 5.26, Open-ECG-Digitizer 10.83 |
| [LITFL](benchmarks/litfl/), 102 real pages (structure only) | layout 91-92%, all structure right 87-88% | | hand-reviewed reference |

SNR and PCC follow each benchmark's own metric: per lead, with a small time alignment and the offset
removed; on PM-ECG-ID a missing or less than half-covered lead counts 0 dB. The Kaggle metric is the
competition's (mean of linear image SNRs, then dB). Local Kaggle numbers are on the training images and
cannot be compared with the leaders' private score.

## Documentation

| Document | What |
|---|---|
| [`solution-writeup/`](solution-writeup/) | the two readers explained Kaggle-style, with figures (dated, with the commit they describe) |
| [`docs/experiments-log.md`](docs/experiments-log.md) | every training and evaluation, with coverage, card, hours and cost |
| [`docs/leaderboard.md`](docs/leaderboard.md) | the development leaderboard (same sets for every experiment) |
| [`docs/web.md`](docs/web.md) | the digitizer in the browser: how it works, build, publish, measured times and agreement with the native reader |
| [`docs/master-plan.md`](docs/master-plan.md) | **the plan**: status and next steps, phases with gates, what depends on the owner |
| [`docs/roadmap.md`](docs/roadmap.md) | the earlier list of next steps (Nov 28) |
| [`docs/kaggle-insights.md`](docs/kaggle-insights.md) | all 21 Kaggle write-ups read, and what each means for ecgdig |
| [`docs/litfl-analysis.md`](docs/litfl-analysis.md) | LITFL page by page: cross-lead checks, the row-registration finding, other digitizers |
| [`docs/litfl-gallery/`](docs/litfl-gallery/index.html) | the 102 LITFL pages as read by six digitizers (ecgdig classical and hybrid, Open-ECG-Digitizer, Kaggle 2nd and 3rd place, the CinC 2024 winner); open `index.html` or `index.pt.html` from disk |
| [`docs/lessons.md`](docs/lessons.md) | what worked, what did not, mistakes not to repeat |
| [`docs/infrastructure.md`](docs/infrastructure.md) | GitHub Actions + RunPod: architecture, rebuild from zero, recipes, costs |
| [`docs/runpod-troubleshooting.md`](docs/runpod-troubleshooting.md) | every RunPod problem met, how to recognise it, what it cost, the safeguard |
| [`docs/README.md`](docs/README.md) | index of the rest (results tables, archive) |

## Examples on PM-ECG-ID (classical reader, Nov 16-20)

Each figure shows the input image, the page rectified by the grid with the extracted trace in blue, and one lead against the ground truth (blue = truth, red = ecgdig). The numbers on each figure are measured with the PM-ECG-ID metric. Images: [PM-ECG-ID](https://doi.org/10.5281/zenodo.13617673) (Iring et al., 2024, GPL-3.0-or-later).

### Good

| | |
|---|---|
| ![](docs/gallery/photos_scans__img_74_page_0.png) | ![](docs/gallery/photos_iphone__img_26_page_0.png) |
| Desk scan, 3x4 + rhythm II (25.5 dB) | Phone photo on cardboard, 3x4 + rhythm II (22.5 dB) |
| ![](docs/gallery/photos_doogee__img_19_page_0.png) | ![](docs/gallery/rotation_15__img_60_page_0.png) |
| Phone photo, 6x2 + rhythm (23.5 dB) | Rotated 15°, 6x2 (18.6 dB) |
| ![](docs/gallery/perspective_transformation_30__img_98_page_0.png) | ![](docs/gallery/digital_data_high_freq_noise_large__img_5_page_0.png) |
| Strong perspective, 3x4 + 3 rhythm strips (17.9 dB) | Digital page with heavy high-frequency noise, 6x2 (22.0 dB) |
| ![](docs/gallery/digital_data_opacity_1__img_79_page_0.png) | |
| Blue trace on a black grid, 18 mm between the columns: chroma ink map and wide column gap (19.8 dB; −3.8 dB before) | |

### Typical

| | |
|---|---|
| ![](docs/gallery/photos_scans__img_85_page_0.png) | ![](docs/gallery/contrast_gamma_0.666__img_70_page_0.png) |
| Desk scan near the scenario median (15.5 dB) | 12x1 whose rows are 2–8 mm apart and cross: the close rows are now found (10.4 dB; 0 dB before) |

### Bad

| | |
|---|---|
| ![](docs/gallery/photos_screens__img_50_page_0.png) | ![](docs/gallery/blur_kernel_31__img_49_page_0.png) |
| Photo of a screen (moiré): the columns are split in the wrong place and the page is read as one sheet of a two-sheet 3x2 | Blur 31: trace and grid merge; a 6x2 page read as three strips |
| ![](docs/gallery/resolution_scale_down_factor_16__img_2_page_0.png) | ![](docs/gallery/photos_crumbles__img_81_page_0.png) |
| Resolution 1/16: a 12x1 page read as 6x2 + rhythm, no lead aligns | Crumpled paper: the grid is lost in the folds |
| ![](docs/gallery/digital_data_opacity_015__img_60_page_0.png) | |
| Opacity 0.15: no trace row is found | |

## Install and use

```bash
pip install -e .
python -m ecgdig ecg.jpg -o out              # out.csv, out.json, out_debug.jpg
python -m ecgdig ecg.jpg --layout 6x2 --ppmm 11.81   # force a layout; 300 dpi = 11.81 px/mm
python -m ecgdig ecg.jpg --row-model row.onnx --page-model page.onnx   # hybrid reader
```

```python
from ecgdig import digitize, Config

res = digitize("ecg.jpg")  # Config() finds layout, speed, duration and gain
res["signals"]  # (12, 5000) float32 in mV; NaN where the lead is not on the paper
res["layout"], res["layout_info"]["confidence"], res["quality"]["global"]
```

Layout hypotheses: `3x4`, `3x4+1/+2/+3`, `6x2`, `6x2+1`, `12x1`, 6-strip pages (`6x1-prec` V1–V6, `6x1-limb` I–aVF) and 3-strip pages, all also in **Cabrera** order (aVL, I, −aVR, II, aVF, III), with free-named rhythm strips and split gain (limb 10 / precordial 5 mm/mV). Outside the library a "free" hypothesis builds the layout from the boundaries and the OCR. A layout can be forced with `Config(layout="6x2")` or `Config(layout=[["I", "V1"], ["II", "V2"]])`.

## Hybrid reader

`Config(row_model="row.onnx", page_model="page.onnx")` adds the networks: the row network's signal
height replaces the classical centre line (its `.json` sidecar gives the horizontal scale, 20 px/mm for
the current model), the page network proposes rows, columns and lead names, and the page is read
with and without it, keeping the better reading. The networks are trained on generated pages from
PTB-XL signals (and, for the row network, real Kaggle training strips); never on PM-ECG-ID or LITFL.
Public weights in `fmenegui/ecgdig-models`: the default row network `row-step1` (trained with
Kaggle training images; released with the data attribution) and page v1-v3 and dewarp v1-v2
(trained without Kaggle data). See [`solution-writeup/hybrid.md`](solution-writeup/hybrid.md).

## In the browser

`web/` is a static site that runs the hybrid reader entirely in the visitor's browser (Pyodide +
ONNX Runtime Web; the image is never uploaded) and returns the 12 leads as CSV, JSON and WFDB, a
redrawn printout and the traced page. Build with `python web/build.py`, publish with
`.github/workflows/web.yml` (GitHub Pages). Needs Chrome or Edge 137+; 2.5-5 min per page on a
2-vCPU machine. See [`docs/web.md`](docs/web.md).

## Pipeline (classical skeleton)

| Stage | Technique |
|---|---|
| Paper | scan test (border as bright as the centre); otherwise GrabCut with border = background and a convex hull, with paper-coloured border pixels kept out of the background seeds; Otsu on the background colour when GrabCut leaks; crop to the sheet when it fills < 30% of the frame |
| Deskew and scale | variance of the projections; grid period by block autocorrelation, with 5 mm vs 1 mm and harmonic checks; scale from the sheet when the grid gives an impossible one |
| Rectification | local Fourier phase of the grid + quality-guided 2D unwrapping seeded in the largest good region → correspondences → RANSAC homography |
| Non-flat paper | 1 mm phase residual → cubic polynomial, then a local field on 5 mm cells (creases), Wiener-shrunk by its own noise; then every major (5 mm) and minor (1 mm) line located one by one, with the trace masked out by colour |
| Grid removal | transmittance model (ink × grid): periodic template by local median (25 mm neighbourhood) + residual per straight row/column; dark grids reached down to the line |
| Binarization | Otsu on thin structures only + hysteresis above the measured grid leakage; local contrast boost per 5 cm block; leftover straight grid pieces and one-sided long vertical lines (grid border) removed |
| Columns | blank gaps (labels inside the gap allowed), equal-width hypotheses or baseline tracks that end and start at column changes; columns with their own row heights moved to stacked rows; QR code and footer rows ignored |
| Rows | horizontal coverage peaks filtered by "looks like a trace"; rows from calibration pulses; common rhythm between rows (simultaneous QRS) to drop headers, rulers and frames |
| Layout | hypothesis and verification: classical OCR of the labels (template matching with TrueType fonts), boundary marks, Einthoven/Goldberger closure, duplicate agreement and a library prior; confidence from the margin; 0/180° decided by the layout when pulses and labels do not |
| Speed and gain | "NN mm/s" read from the text and checked by QRS width / RR; gain per row from the 1 mV pulse (step pulse = split gain), snapped to standard values |
| Time origin | sub-pixel left/right edges of each row vote for x₀ (the beat registration across rows is off by default since Nov 29: `Config.row_register`) |
| Tracking | Viterbi over the ink segments of each column: continuity, saturated baseline prior, penalty for flat stretches on another lead's baseline, rigid translation of steep strokes, weak-ink bridges, failure state |
| Centre line | morphological inversion of an elliptical pen (opening of the top edge, closing of the bottom edge), then analysis-by-synthesis (Gaussian pen + blur estimated on the image) on thin traces |
| Fusion | confidence-weighted mean of repeated copies; least-squares projection onto I − II + III = 0 and aVR + aVL + aVF = 0, with occluded samples absorbing the correction |
| Quality | per-lead and per-page score without ground truth (`res["quality"]`) |

## Benchmarks, tests and development

```bash
make install-golden                       # pip install -e ".[hybrid,bench,dev]" -c requirements/golden.txt; + ".[train]" for torch
make lint                                 # ruff lint + format check (also a pre-commit hook and a CI job)
make test-fast                            # everything but the slow sweeps and trainings (~8 min on 2 vCPU)
make test                                 # the whole suite: 275 tests (~25 min on 2 vCPU)
make golden-exact                         # the readings of 23 fixed cases, md5-exact (the check for speed-ups)
make coverage                             # line coverage with the missing lines (89% of 10.9k lines)
python -m ecgdig.synth data/test 15 heavy 3x4+1     # synthetic pages with ground truth
python -m ecgdig.evaluate data/test                 # SNR per image and per lead
```

What the tests cover: unit tests of the stages on hand-built inputs; **reference implementations**
that every optimised function must match (`tests/test_equivalence.py`); **property-based tests**
(hypothesis: the Einthoven projection, both metrics, the isotonic helpers, the layout library, the
row decoder); functional tests that read synthetic pages with exact ground truth under every
`Config` switch, eight page transforms, every layout of the library and real LITFL pages; the
optional networks as tiny ONNX stand-ins (`tests/tinymodels.py`) or oracle predictors; every
training script for two CPU steps with its ONNX export; the evaluators, the kit and the Kaggle
kernel end to end on fake databases; the per-call caches (`tests/test_scope.py`,
`tests/test_caches.py`); the infrastructure rules. **`tests/test_golden.py`** stores the signals
of 23 fixed cases (synthetic layouts and degradations, upside-down, restoration, LITFL, tiny
networks, and the trained default networks where `ECGDIG_GOLDEN_MODELS` has them), also read with
`threads=3`: a speed-up or clean-up must keep them. They belong to the library versions of
`requirements/golden.txt` (OpenCV 5.0 → 5.1 alone moves them by up to 2.3 mV; elsewhere they skip
and say which versions differ) and are md5-exact on the machine that made them (`make
golden-exact`); on every push CI also reads the cases with the parent commit's reader on the same
runner and requires the current reader to match it md5-exact (differential check), since another
CPU's SIMD rounding flips near-tie choices. Only a deliberate change of the reading regenerates them (`python tests/golden/make_golden.py
--local`), said in the commit. CI (`.github/workflows/tests.yml`): lint, the suite on Python 3.13 in
the golden environment and on Python 3.10 with the newest dependencies, with a coverage floor, and
the training scripts with torch CPU. How to contribute:
[`CONTRIBUTING.md`](CONTRIBUTING.md); release notes: [`CHANGELOG.md`](CHANGELOG.md).

- [`benchmarks/pmcardio/`](benchmarks/pmcardio/): PM-ECG-ID, locally on a sample or the whole database on GitHub Actions, with ablation switches.
- [`benchmarks/physionet/`](benchmarks/physionet/): Kaggle PhysioNet training images, with an oracle error decomposition and an HTML report.
- [`benchmarks/litfl/`](benchmarks/litfl/): 102 real pages with a hand-reviewed structural reference.
- [`benchmarks/topsol/`](benchmarks/topsol/): probe pages and the other digitizers (Kaggle 2nd-4th place, Open-ECG-Digitizer, ECG-Digitiser).
- `scripts/make_gallery.py`, `scripts/example_figure.py`, `scripts/internet_figures.py`: the figures in `docs/`; `solution-writeup/make_figures.py`: the write-up figures.

## Repository

| Folder | What |
|---|---|
| `ecgdig/` | the digitizer (classical stages + ONNX runners of the networks) |
| `hybrid/` | training code of the networks, data generators, `hybrid/gpu/` (RunPod pods driven by GitHub Actions) |
| `benchmarks/` | evaluators: PM-ECG-ID, Kaggle, LITFL, probe pages, other methods, selector, oracle |
| `kaggle/` | the Kaggle submission kernel |
| `web/` | the in-browser digitizer (static site; `docs/web.md`) |
| `kit/` | printable ECG pages with ArUco markers, for real photos with exact labels |
| `solution-writeup/` | the write-ups and the script of their figures |
| `docs/` | log, leaderboard, roadmap, lessons, infrastructure, analyses |
| `tests/` | unit, functional and golden-output tests (`tests/golden/`), tiny ONNX stand-ins, infrastructure rules (`tests/test_infra_rules.py`) |

## Known limitations

- Rows whose traces cross (2–8 mm apart) cannot be separated by horizontal bands; the amplitude where two tall QRS merge is genuinely ambiguous and falls back on another copy of the lead or on Einthoven.
- At internal 3x4 boundaries the separator mark hides ~10 ms on each side; a QRS exactly there is extrapolated.
- When the trace starts right at the falling edge of the pulse, t = 0 depends on the device convention (up to ~±50 ms, the same for all leads).
- Without any grid, the scale comes from `--ppmm` or from the sheet size.
- Heavy blur, very low resolution, crumpled paper and near-invisible traces remain the weak points.

## License

Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). The figures in `docs/gallery/` are derived from PM-ECG-ID images and stay under GPL-3.0-or-later, like their source.

## References

- Demolder A et al. High precision ECG digitization using artificial intelligence. medRxiv 2024.08.31.24312876.
- Iring A et al. PMcardio ECG Image Database (PM-ECG-ID). Zenodo, 2024. doi:10.5281/zenodo.13617673.
- Reyna MA et al. Digitization and classification of ECG images: the George B. Moody PhysioNet Challenge 2024.
- Shivashankara KK et al. ECG-Image-Kit: a synthetic image generation toolbox to facilitate deep learning-based electrocardiogram digitization. Physiol Meas, 2024.
- Badilini F et al. ECGScan: a method for conversion of paper electrocardiographic printouts to digital electrocardiographic files. J Electrocardiol, 2005.
- Ghiglia DC, Pritt MD. Two-Dimensional Phase Unwrapping: Theory, Algorithms, and Software. Wiley, 1998.
- Hartley R, Zisserman A. Multiple View Geometry in Computer Vision. Cambridge, 2004.
- Fischler MA, Bolles RC. Random sample consensus. Commun ACM, 1981.
- Rother C, Kolmogorov V, Blake A. GrabCut: interactive foreground extraction using iterated graph cuts. SIGGRAPH, 2004.
- Serra J. Image Analysis and Mathematical Morphology. Academic Press, 1982.
- Otsu N. A threshold selection method from gray-level histograms. IEEE SMC, 1979.
- Viterbi AJ. Error bounds for convolutional codes and an asymptotically optimum decoding algorithm. IEEE Trans Inf Theory, 1967.
