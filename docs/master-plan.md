# Master plan: ecgdig as the best ECG digitizer

**This is the plan every session follows** (owner's decision, Nov 30, 2026). `CLAUDE.md` points here.
At the start of a session: read §0 (status and next steps) and take the first open item that is
not blocked. When an item is done, tick it here in the same commit as the work, with the run ids
and the result, and add the line to `docs/experiments-log.md` as usual. A change of the plan itself
(a phase, a gate, the order) needs the owner's ok; say so in the commit.

- Written Nov 29-30, 2026 from the code at `fa5d9d2` (main = r4): `ecgdig/`, `hybrid/`, `kaggle/`,
  `benchmarks/`, the experiment diary up to §13, the lessons and the roadmaps. Figures for PMcardio,
  ECG-Image-Database and Open-ECG-Digitizer were checked in the sources listed at the end; the
  Kaggle ones come from `docs/kaggle-insights.md`. Estimates are marked as estimates.
- The Portuguese original is in the claude.ai project "Digitalização ECG" (`claude/master-plan.md`).
- The board: [Whiteboard "Plano mestre do ecgdig"](https://claude.ai/artifact/4rjNwwmL7iTgsnfrJ1ci99)
  (owner only); its content is reproduced in §6.
- `docs/roadmap.md` holds the earlier list (Nov 28). Where it disagrees with this file, this file
  wins.

## 0. Status and next steps

Order of work (amended Nov 30, see §11): the free structural fixes first, then Phase 0, then
Phase 1. A box is ticked only with its evidence (run ids, numbers with coverage, both metrics).

**Now (free, no RunPod):**

- [ ] **A1. Structural failures of the worst PM-ECG-ID ECGs**, fixed generically. Evidence
  (diary §13): if the 10 worst ECGs read like the median ECG, the image mean rises +0.70 dB (5:
  +0.40, 15: +0.91). One fix at a time, each with a synthetic test of the same kind of page and
  checked on LITFL and Kaggle dev; then the whole-database pair.
  - [ ] 12x1 pages: the time axis is read ~16 ms late on every lead (found by
    `tests/test_digitize_functional.py`); 5 of the 20 worst ECGs are 12x1 (LPAE_06282, 02926, 04794,
    19202, 12879).
  - [ ] 3x4+1R pages whose layout is wrong on every image (LPAE_12432, 06918) and the 3x4 page
    wrong on 98% (LPAE_19309).
  - [ ] 6x2 pages with the layout right on 35-63% (LPAE_13962, 18227, 18552, 04957); the two time
    conventions of multi-column pages (ecg-image-kit's 6x2 shows 0-5 s in both columns).
  - [ ] The three library layouts read under another name (xfail in `test_layouts`).
- [ ] **A2. PM-ECG-ID split and adoption rule** written in `docs/` before the next decision:
  50 ECGs for decisions, 50 held out for milestones, bootstrap confidence intervals per ECG.
- [ ] **A3. Whole-database pairs on free runners:** classical restoration with choice + page v4
  step 9,000 (dev +0.28); decide `EXT_ON_D` + `ORIENT_PRIOR` (whole PM +0.04; note that the
  whole-database PM runs behind the current numbers had both on, while the library default has both
  off).
- [x] **A4. Models for the workflows from the public releases** (Dec 1): `pmcardio.yml` and
  `kaggle-full.yml` take `release:<tag>` (`benchmarks/fetch_model.sh`, tested); use
  `row_model_run=release:row-step1 page_model_run=release:page-v3`.
- [ ] **W. Public web digitizer** (owner's request, Dec 1): a site that takes an ECG image and returns
  the 12 leads (CSV, WFDB, JSON), the rectified page with the trace and a clean redrawn printout,
  with the best model (hybrid: row-step1 + page-v3, both public since Dec 1). The owner chose the
  browser (private, no server) over a server.
  - Probe (Dec 1, diary §14): the classical reader runs under Pyodide after one dtype fix,
    3-4.4x slower than native, layouts equal, samples not bit-identical (near ties, as across CPUs).
  - [x] Site built and checked end to end in headless Chrome (Dec 1, diary §15, `docs/web.md`):
    `web/`, `ecgdig/export.py`, `web.yml`, `tests/test_web.py`. Hybrid in the browser: synthetic
    page 26.0 dB vs truth (native 25.7), LITFL 0002 37.6 dB against the native reading with equal
    layout and NaN mask; 2.5-5 min per page on this 2-vCPU machine (networks ~2/3 of it).
  - [x] Published Dec 1 at https://fmenegui.com/ecg-classic/ (web.yml run 46782727044). Checked live
    in headless Chrome: hybrid on the sample page 211 s (networks 142 s, CPU, two threads through the
    service worker, runtime from jsDelivr), 25.7 dB vs truth, 12 of 12 leads.
  - [ ] Check the WebGPU path on a real GPU (guarded by a self-test; unchecked), then close W.

**Then (needs RunPod funds; balance 2.43 USD on Nov 29):**

- [ ] **Phase 0** (§7): GPU inference path, Kaggle kernel on GPU with the hybrid on 100% of the
  images, whole-database baselines with 100% coverage, PM report in three modes.
- [ ] **Phase 1** (§7): label factory, first on 200 Kaggle records with a residual report.

**Waiting on the owner (§9):** kit photos, RunPod balance (~50 USD to start), ok to use the Kaggle
template and the winners' code offline for labels only, request for the Ahus database.

**Done:**

- [x] Beat registration across rows off by default (`Config.row_register=False`, commit
  `1361c96`, Nov 29): PM whole +0.26 dB on 3,283 ECGs (54.7%), Kaggle whole +0.03 dB on 3,510
  images (39.9%).
- [x] Limb-lead filling measured (`fill_limb`, Nov 30, 46329940887 / 46329943719): PM dev −0.28 dB
  (300 ECGs, 5%), Kaggle dev +0.03 (540 images, 6.1%); not adopted. Only 0.17% of the leads are
  fillable (failures are whole rows or pages), and the current filler writes values outside the
  printed window of a lead.
- [x] Flip TTA of the row network measured (Nov 28): PM dev +0.11, Kaggle dev −0.06; not adopted
  (§4, finding 3: the default row network saw flipped strips on reused steps).

## 1. Verdict

1. **Beating PMcardio is within reach.** About 2.5 dB are missing on PM-ECG-ID and the levers are
   already measured in the diary. Estimated chance: ~55% in automatic mode, ~65-70% under their
   paper's protocol (speed and gain given). These chances are opinions, not measurements.
2. **Beating the Kaggle 1st place is a jump in class.** About 9.6 dB are missing on the hidden
   test. Without a template this needs another way of reading the trace, not more tuning.
   Estimated: ≥ 20 dB ~60%; ≥ 22 dB ~30%; > 23.33 dB ~10-15%.
3. **What holds us back is not a lack of heuristics.** Four causes: real labels that depend on our
   own reader; networks downstream of the classical geometry, which fails first; trainings of
   ~2 USD; a slow decision cycle on half of the database.
4. **Largest immediate return:** exact labels on real images (a label factory by digital twin) and
   the kit photos, which only the owner can take.
5. **"Best in the world", defensibly** = 1st on PM-ECG-ID + best template-free method on the Kaggle
   hidden test + a wide lead outside the format (probe pages, LITFL, kit, Ahus) + clinical validity
   + speed. The lead outside the format we already have.

## 2. Scoreboard (Nov 29)

| Database | ecgdig | Target | Missing |
|---|---|---|---|
| PM-ECG-ID, mean of the scenarios | ~12.0 dB (54.7% of the database) | 14.48 | ~2.5 |
| PM by group: 19 hard / 29 middle / 12 easy | 5.2 / 13.6 / 17.3 | 11.1 / 15.8 / 16.7 | 5.9 / 2.2 / ahead 0.6 |
| PM, failed leads | 9.4% (dev) | 6.62% | 2.8 points |
| Kaggle, hidden test (private) | 13.69 | 23.33 | ~9.6 |
| Kaggle, training images | 19.6 (39.9% of the database) | ~27 (1st place CV) | ~7 |
| Time per page | ~17 s on 2 vCPU (LITFL); median 75 s per ECG on PM | PMcardio 4.9 s (hardware not given) | 3-15x |

The PM groups are from write-up v1.3 (run with registration on, 62.7% of the database);
registration off added +0.26 dB afterwards.

## 3. Diagnosis

### 3.1 The two metrics ask for opposite things

**Kaggle** sums the power of the 12 leads per image (II counts 10 s) and averages images linearly
(simulation: synthetic Gaussian-sum ECG at 500 Hz, official metric; indicative values):

- One lead at 0 dB pulls an image from 30 dB to ~8-11 dB: completeness per image matters more than
  the mean per lead.
- A constant time-origin error of 0.2 samples (0.1 px at 10 px/mm) caps an image at ~32 dB;
  0.5 samples at ~24 dB.
- With the training mix of image types, 23 dB needs ~30 dB on clean images and ~20 on degraded
  ones; the leaders' CV ~27 corresponds to roughly 35 / 22 (inferred). We are at ~27 / 14-18.

**PM-ECG-ID** averages dB per lead, a failure counting 0. The worst cases and low-amplitude leads
dominate, where a small absolute error (0.5 mm drift) already costs many dB.

### 3.2 Where the gap to PMcardio is

- Our 19 worst scenarios (blur ≥ 21, resolution 1/8 to 1/32, crumpled and bent photos, brightness
  ±160, opacity 0.15, ...) account for ~1.9 dB of the gap; the 29 middle ones for ~1.1 dB.
- Structure is worth ~1.3 dB: on the middle scenarios 20-45% of the pages get a layout other than
  the printed one. The rest is the trace on degraded pages even with the right layout (blur ≥ 21
  stays at −0.6 to +3 dB).
- **Per ECG (diary §13):** the 100 ECGs repeat over up to 60 scenarios, and deterministic structure
  failures of a few ECGs cost a lot: the 10 worst read like the median would add +0.70 dB.
- The choice between the classical and the page-network reading is right on 72% of the
  disagreements; an oracle would give up to +0.6 dB.
- In their paper speed and gain are user inputs and the format may be; the text does not say which
  mode their evaluation used. Our assisted runs (Nov, models of the time): speed and gain given
  +0.18 dB; with the format too, failed leads 11.0% → 5.4-5.5%, below their 6.62%. A fair
  comparison shows the modes side by side.
- They trained the grid on 176 annotated images and the trace on 232. We have no real photo with a
  label independent of our reader yet.

### 3.3 Where the gap to the Kaggle leaders is

- **13.69 underestimates the hybrid.** The kernel runs on CPU with an 8.3 h budget and falls back to
  the classical reader (or zeros) when time runs short. The classical reader lost 4.5 dB from
  training to hidden images, the hybrid 5.9. Estimate: with a GPU kernel the current hybrid is near
  15 dB.
- **The hidden test is probably another source of signals.** ECG-Image-Database has 977 PTB-XL
  records (our training) and 1,000 from Emory. That explains the ~4 dB CV-to-private drop the
  leaders also had, and calls for training signals from several sources.
- **Clean page:** on E0 (the generator's default sheet, unseen ECGs) the 2nd place reads 29.9 dB,
  we 26.7. Of the ~3 dB, 1.5-2 are sub-sample origin, scale and gain (diary oracles, measured
  before the current model); the rest is shape.
- **Degraded pages:** 14-18 dB against ~22 (by §3.1). Shape of the trace in real captures, exactly
  where we have no exact label.
- **Existence proof:** the 7th place (22.48 dB) uses no template rectification: it detects the
  leads, crops and regresses the signal (trained on 3x4+1 only). That kind of architecture comes
  within 1 dB of the top.

### 3.4 Root causes

1. **Labels.** Real strips are labelled with our reader's geometry and kept only with correlation
   ≥ 0.90 (`hybrid/realstrips.py`, `MIN_CORR`). Hard cases stay out and the network inherits our
   errors. When the label was exact (ecg-image-kit pages, Nov 26) came the largest single gain of
   the project: +1.26 dB on Kaggle.
2. **Order of the stages.** The page and row networks get the page already rectified by the
   classical geometry. With blur, 1/16 or crumpled paper the grid disappears, the geometry fails and
   nothing learned can save it.
3. **Training scale.** ResNet34, 4 h of one 3090, ~2 USD per model. The top teams used 10-60 times
   more (6th place: 24 RTX 3090 for 10 h), with a signal loss and wider input.
4. **Decision cycle.** Each evaluation recomputes everything; whole-database runs stopped at the 6 h
   limit with 40-63% coverage, and the rule is to decide on the whole database. No per-stage metric
   on real images.
5. **Selection.** Four "read twice and choose" paths with a weak internal score (AUC 0.75 for a bad
   lead; 72% right on the page choice). Doubles the time and leaves gain on the table.

## 4. Code audit (lines at `fa5d9d2`)

1. **10 px/mm bottleneck and three cubic interpolations before the network.** `geometry.rectify`
   takes the page to 10 px/mm (l. 706) and resamples again with the non-rigid field (l. 732-773);
   the row network stretches x2 with another cubic (`inkmodel.py` l. 82; the same in training,
   `rowgen.py` l. 256). The "20 px/mm" is interpolated, not read from the original, and 16 Mpx
   photos lose resolution. For the Kaggle 1st place, resampling from the high-resolution image
   instead of the reduced one gave 23.83 against 21.27 dB (one image); the 8th place cuts from the
   original in one step.
2. **Row-network loss.** BCE with weight 20 on a sparse label (`train_gpu.py` l. 408 and 616), no
   signal loss. On Kaggle: column softmax with cross-entropy +1 dB (8th), SNR loss +1.6 dB (11th),
   soft-argmax with a signal loss "the largest gain" (26th).
3. **Mirroring in training only on reused steps.** `gpu_aug` (with random horizontal and vertical
   flips) runs only with `--reuse > 1` (l. 554-607). Correction (Dec 1): the default row network
   (step 1) was trained with `reuse: 3` (its `meta.json`), so it did see flipped strips on about
   two steps in three; flip TTA still hurt Kaggle (−0.06). The 13th place gained +0.6 dB with hflip.
4. **No EMA, no long schedule, a signal bank from PTB-XL only** (`hybrid/ptbxl/`).
5. **Partial Einthoven fusion.** `einthoven_fuse` (l. 3088) makes two separate projections; it does
   not use the long II against aVR/aVL/aVF nor the 2-degree-of-freedom space of the six limb leads,
   and does not point at the wrong lead.
6. **Kaggle kernel** (`kaggle/submission.py`): CPU, falls back to classical (l. 46-48 and 170-178),
   an unread lead is written as zeros (l. 191).
7. **Code structure.** `digitize.py` has 3,132 lines, nested functions and 47 module globals as
   lists (`X = [False]`, `_PRE`, `ORIENT_FORCE`). A stage cannot be trained or measured alone and
   there is no per-stage artifact cache.
8. **Evaluation.** Environment not pinned in the evaluation workflows (OpenCV 5.0 → 5.1 moved up to
   2.3 mV); adoption decided on the test database itself, without a held-out half; 12x1 read 16 ms
   late; three layouts with the wrong name (xfail); ecg-image-kit's 6x2 (both columns 0-5 s) with
   45% failures.
9. **Default weights not published** (trained on Kaggle strips): the README's result cannot be
   reproduced by third parties.

Not a bottleneck today: the linear resampling (`np.interp`, l. 2884); its ceiling is ~40 dB at
10 px/mm and ~50 dB at 20 px/mm in simulation.

**Good and kept:** proven generality (probe pages 21.6 dB against 6.6 for the Kaggle 2nd place;
LITFL 102 of 102 read against 2 of 102), 275 tests with golden outputs and the differential CI check,
the diary and the pairing rule, the ArUco kit, documented infrastructure.

## 5. Principles

1. **Exact labels on real images, independent of the reader**, before any new training.
2. **Learn where the pixel decides, from the original image**, with a per-stage metric measured on
   real images (geometry in mm, structure in F1, trace in µV and ms).
3. **The classical reader becomes verifier and fallback** (physics, OCR, Einthoven) and stops being
   the first to fail. The 100% classical reader stays available.
4. **No template at inference.** The Kaggle template and the winners' code enter offline only, to
   label.
5. **One variable at a time, paired on the same database, confidence intervals per ECG, half of PM
   held out.**
6. **Still in force:** PM-ECG-ID and LITFL never in training; the Kaggle holdout by record; cheap
   cards; the diary the same day (`CLAUDE.md`).

**Do not repeat (measured):** tuning classical flags (+0.04 dB); more real strips with the same label
(neutral); stronger blur and 1/32 in the row network (−0.19); a larger encoder at the same budget
from ImageNet (−0.41); a learned restorer (−0.04; classical Wiener is better); dense dewarp without
real labels (neutral); alignment to a QRS instant (−2.83) and the registration across rows; global
priors and smoothing of confident samples; refusing leads with the current score; flip TTA on the current row network; filling limb leads as `fill_limb` does now (−0.28 on PM dev).

## 6. The board

The Whiteboard (link at the top) in one picture: exact labels first, then precision and robustness
in parallel.

```mermaid
flowchart LR
  P0["Phase 0<br/>Measure: GPU kernel,<br/>whole database"] --> P1["Phase 1<br/>Label factory<br/>(digital twin)"]
  P1 --> P2["Phase 2<br/>Trace v3: exact label,<br/>signal loss, read from the original<br/><i>precision front (Kaggle)</i>"]
  P1 --> P3["Phase 3<br/>Learned geometry (grid)<br/><i>robustness front (PM-ECG-ID)</i>"]
  P3 --> P4["Phase 4<br/>Learned structure (page)"]
  P2 --> P5["Phase 5<br/>Post-correction,<br/>confidence, ensemble"]
  P4 --> P5
  P5 --> P6["Phase 6<br/>Proof: clinical,<br/>speed, paper"]
```

| Phase | Gate (on the board) |
|---|---|
| 0 | real score on the hidden test |
| 1 | 95% of the training images with an exact label |
| 2 | Kaggle holdout ≥ 22 dB, hidden ≥ 19 |
| 3 | grid error ≤ 0.3 px |
| 4 | PM ≥ 13.8 dB |
| 5 | PM ≥ 14.6 dB, Kaggle hidden ≥ 22 |
| 6 | clinical validity, under 5 s per page |

Board table: PM-ECG-ID 12.0 dB today, target 14.48; Kaggle hidden 13.69, target 23.33. Bottom lane,
"depends on you": photograph the kit (60 pages, ~8 captures each, ~2 h); RunPod balance (~50 USD to
start, 200-350 in all); ok to label offline (Kaggle template only to generate labels); request the
Ahus database (1,596 real images with the signal).

## 7. Phases, with gates

### Phase 0: measure for real (2-3 days, ~5 USD)

- GPU inference path for the networks (onnxruntime-gpu or torch), used by the kernel and the
  evaluations.
- Kaggle kernel on GPU, the hybrid on 100% of the images, the mode recorded per image; late
  submission. No lead is written as zeros: a lost limb lead is rebuilt from the others (within its
  printed window only, see §11).
- Whole-database baseline with 100% coverage and the environment pinned to
  `requirements/golden.txt`. With the speed-ups of Nov 28-29 it should fit the free runners;
  otherwise a pod with a cheap GPU running the networks on the GPU (estimate 1-3 USD per run).
- PM-ECG-ID split by ECG: 50 ECGs for decisions, 50 held out for milestones. Bootstrap per ECG.
  Adoption rule written before the experiments.
- PM report in three modes: automatic; speed and gain given (as in their paper); format given too.
- Free diagnostics: how many Kaggle images have their SNR capped by a single lead; on PM, error by
  lead amplitude and by band (slow drift against QRS).
- Adopt what already has a favourable pair after the whole run: classical restoration with choice
  (+0.16 dev; blur +0.9) and page v4 step 9,000 (+0.12; together +0.28).
- **Gate:** the hybrid's real score on the hidden test; baselines with 100% coverage and confidence
  intervals.

### Phase 1: label factory and stage scaffolding (~1 week, ~10-15 USD)

- `PageMap`: a geometry object with a round trip (original pixel ↔ page mm), composing the
  homography and the non-rigid fields. `sample_strip()` cuts any strip from the original in one
  step, at any resolution.
- Per-stage artifact cache on disk (geometry, structure, strips). Changing only the trace network
  re-evaluates the development sets in minutes and the whole database in under an hour on a cheap
  GPU (estimate).
- **Digital twin on the Kaggle training set:** image 0001 is labelled from the generator's known
  geometry and the true signal (the 500 Hz PTB-XL originals); each capture 0003-0012 is matched to
  its own 0001 by dense matching (RoMa/MINIMA or LightGlue + TPS) and inherits the labels. Out come,
  in original-image pixels: the grid points, a sub-pixel polyline per lead, boxes, baselines,
  pulses and texts. Quality control by our classical grid where it is reliable, by the ink and, on a
  sample, by the 5th place's registration.
- That is ~6,100 real captures with exact labels (766 records outside the holdout x 8 types), ~1,500
  of them phone photos (0005, photo of paper; 0006, photo of a screen).
- **Exact synthetic pages of every layout and style** (ecg-torch-renderer, ecg-image-kit with
  several configurations), with the PM family of degradations applied by our code to our own pages,
  and a signal bank from several sources (PTB-XL, CPSC, Georgia, Chapman, Ningbo, CODE-15%).
- **Kit:** the owner's photos, labelled by ArUco plus the twin; markers erased before training.
- **Per-stage scoreboard** on the real holdout: geometry error (mm), structure (F1, rows right),
  trace (µV, QRS peak, ms at the origin).
- **Gate:** ≥ 95% of the training images labelled with a median residual ≤ 0.5 px; the current
  reader measured stage by stage on real images for the first time.

### Phase 2: trace v3, the precision front (1-2 weeks, ~80-120 USD)

Each item is one experiment, judged first on the trace scoreboard (minutes), then on the
development pair:

1. Same network, real strips with the twin's label, including the pages we read badly today.
   Isolates the effect of the label.
2. Strips cut from the original in one step, at 20x10 and then 40x20 px/mm.
3. Column softmax with a Gaussian target (larger sigma on steep stretches), expectation decoding,
   and a signal loss in mV (SNR + L1) through soft-argmax.
4. Geometry jitter at the cut (±0.5-1 px), hflip and vflip, colour style. Only then flip TTA.
5. A boundary head (start, lead change, end, sub-pixel) trained on our own strips; replaces the
   classical sub-sample origin and the separate start network.
6. Capacity and schedule: ConvNeXt-T/S from the current weights, EMA, 24-48 GPU hours;
   distillation to ResNet34 for the CPU path.
7. Context across simultaneous rows (after the above).

**Gate:** Kaggle holdout ≥ 22 dB (clean ≥ 30, degraded ≥ 18.5); E0 ≥ 30; PM dev +0.5 dB with no
group worse; hidden test ≥ 19.

### Phase 3: learned geometry, the robustness front (1-2 weeks, in parallel, ~30-40 USD)

- A network for the grid intersections on the original image (5 mm, sub-pixel), trained on the real
  twins, the kit and synthetic photos, with colour variation and the PM degradations. It is what
  PMcardio does (Dotter) and what the Kaggle 4th, 5th and 21st do; a grid is a grid, not a
  template.
- Indexing by neighbour consistency and a local map per cell; the classical Fourier phase stays as
  seed, verifier and fallback.
- Without a visible grid (blur 41, 1/32): scale and orientation from the pulse, the paper size and
  the regularity of the leads, on the raw photo.
- The difference from the dewarp and the phase network already tried: an exact real label, a
  0.05 mm target and a stage metric.
- **Gate:** grid-point error on real holdout photos with median ≤ 0.3 px and p95 ≤ 1 px; PM photo
  groups +1 dB.

### Phase 4: learned structure (1-2 weeks, ~30-50 USD)

- Page network v5 on the `PageMap` canonical page and a variant on the raw photo: lead instances
  (baseline, start, end, name), pulses, texts, orientation. Trained on synthetic pages of every
  layout with the PM degradations plus real captures, with balanced sampling so it does not learn
  only the Kaggle 3x4+1.
- One reading only: the network proposes, the classical layout engine verifies (OCR, Einthoven,
  duplicates) and scores joint hypotheses. Re-read only where the check fails.
- Selector and confidence calibrated on real captures (the selector on synthetic pages did not work
  for lack of capture effects).
- Generic fixes: both time conventions on multi-column pages, the 16 ms of 12x1, the three layouts
  with the wrong name (moved forward to A1, §0).
- **Gate:** layout as printed ≥ 90% on the middle scenarios and ≥ 65% on the hard ones; failed
  leads ≤ 6.5% in automatic mode; PM ≥ 13.8.

### Phase 5: post-correction, confidence and ensemble (~1 week, ~20-40 USD)

- A 1D refiner of the 12 leads with the mask of what was read, layout-agnostic, trained on signals
  from several sources; it only touches low-confidence samples.
- Generalized limb fusion (weighted least squares in the 2-degree-of-freedom space, with alignment
  and a residual gate); rebuilding a failed limb lead within its printed window.
- Calibrated confidence per lead (entropy of the column distribution, closure residual). Policy per
  metric: on PM, a lead with predicted SNR < 0 becomes a failure (oracle +0.28 dB); on Kaggle, never
  zeros.
- An ensemble of 2-3 trace models and TTA in the Kaggle kernel, median at the signal level.
- **Gate:** PM ≥ 14.6 on the whole database and on the held-out half; Kaggle hidden ≥ 22.

### Phase 6: proof (ongoing)

- Final run: PM (whole and held-out half, three modes), Kaggle hidden test, probe pages, LITFL, the
  kit's test pages, Ahus and Emory if released.
- Clinical validity: PR, QRS, QT, ST deviation at J+60 (µV), amplitudes, and diagnostic agreement of
  a classifier on the original against the digitized signal.
- Speed: < 5 s per page on a cheap GPU and < 15 s on CPU (one reading, batched networks, distilled
  model).
- Paper and public weights.

## 8. Targets per milestone

| Milestone | PM, mean of the scenarios | Kaggle holdout | Kaggle hidden |
|---|---|---|---|
| Today | ~12.0 | 19.4 | 13.7 |
| Phase 0 | 12.3 | 19.4 | measure (estimate ~15) |
| Phase 2 | 12.8 | ≥ 22 | ≥ 19 |
| Phases 3 and 4 | 13.8-14.2 | ≥ 23 | ≥ 20.5 |
| Phase 5 | ≥ 14.6 | ≥ 25 | ≥ 22 |
| To pass the 1st | n/a | ~27.5 (clean ~35, degraded ~23) | > 23.33 |

Estimated total cost: 200-350 USD over 6-8 weeks at the current pace, on cards up to 0.5 USD/h. The
weekly free Kaggle GPU quota serves trainings that use Kaggle images (the data does not leave
Kaggle).

## 9. What depends on the owner

1. **Photograph the kit** (PDFs sent on Nov 22): 60 pages, ~8 captures each: scanner; frontal photo;
   photo at ~30°; side light with shadow; curved paper; folded or crumpled and flattened; from far
   (page in 1/3 of the frame); PDF on a screen. Two phones, ~2 hours. Pages 100-119 are for testing
   only.
2. **RunPod balance:** 2.43 USD on Nov 29. With ~50 USD, Phases 0 and 1 and the first Phase 2
   trainings run.
3. **Confirm the offline use** of the Kaggle template and the winners' code only to label (already in
   the owner's plan of Nov 25).
4. **Weights trained on Kaggle data: decided (Dec 1).** The owner decided to publish them; the
   release carries the attribution (PTB-XL CC BY 4.0, ECG-Image-Kit / ECG-Image-Database, the
   Kaggle training set). The competition rules' licence text was not checked from here.
5. **Accept the PM split** (decision / held out) and the three-mode report.
6. **Request the Ahus database** from the Open-ECG-Digitizer authors: 1,596 real images of 266 ECGs
   with the raw signal, available on request.
7. **Freeze `classic` and `weight-programming`** as references and focus on the hybrid.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Learning the Kaggle format from its real captures | balanced sampling with synthetic pages of every layout and the kit; probe pages, LITFL and PM gate every adoption |
| Dense matching failing on the worst captures | residual control; a second route by our classical grid on both images; drop rather than mislabel |
| Selection on the test database inflating the result | PM half held out; the kit's test pages and the Kaggle hidden test as outside judges |
| Another GitHub block (the old repository fell on Nov 22, no stated reason) | heavy runs on cheap pods as they grow; Actions for CI and the development sets; copies of docs and weights outside GitHub |
| RunPod network volumes (three stopped answering) | the volume-free path, already validated; data rebuilt on the pod |
| Larger training not paying off | gates per phase; Phase 2 starts with the cheapest item (the label), not the encoder |
| Hidden test from another signal source | signal bank from several sources; refiner never trained on PTB-XL alone |

## 11. Amendments of Nov 30 (review of this plan against the data)

1. **Structural fixes move forward to the start (A1 in §0).** The per-ECG analysis of the whole run
   (diary §13) shows deterministic structure failures of a few ECGs worth +0.4 to +0.9 dB, at no
   cost and without the label factory. They stay generic: a synthetic test of the same kind of
   page for each fix, checked on LITFL and Kaggle; diagnosis on PM-ECG-ID is allowed, tuning to it
   is not.
2. **Rebuilding limb leads is small.** Only 0.17% of the leads are fillable from the other two of
   their trio, and the current `fill_limb` cost −0.28 dB on PM dev because it writes outside the
   printed window. In Phase 0 and 5, rebuild only inside the lead's printed window, and on Kaggle
   only to avoid zeros.
3. **Budget in steps.** Phases 0 and 1 fit in ~15-20 USD; Phase 2 starts only after the twin has
   proved the label (gate of Phase 1).
4. **The chances in §1 are opinions**; decisions follow the gates and the paired runs only.
5. **A second plan received the same day** (an outside review) adds nothing new beyond this file: its
   items are here (registration off: done; flip TTA: measured; restoration + page v4: A3; 12x1,
   orientation, layout names: A1; distribution loss and jitter: Phase 2; selector on photo-like
   pages: Phase 4; post-correction: Phase 5; kit for bent and crumpled pages: Phase 3). Its "14.4%
   failures on digital pages" is from Nov 17; on Nov 29 the failed leads were 8.2% overall.

## Sources

- Repository `fmenegui/ecg-classic` @ `fa5d9d2`: `docs/experiments-log.md`, `docs/lessons.md`,
  `docs/roadmap.md`, `docs/kaggle-insights.md`, `solution-writeup/hybrid.md`, `docs/results/`.
- Demolder et al., High precision ECG digitization using artificial intelligence, medRxiv
  2024.08.31.24312876 and Journal of Electrocardiology (2025): easy / medium / hard groups 16.68 /
  15.79 / 11.10 dB; 6.62% failures; 4.86 s per ECG; speed and gain given by the user; 176 and 232
  annotated images.
- Reyna et al., ECG-Image-Database, arXiv 2409.16612: 977 PTB-XL records and 1,000 from Emory,
  35,595 images.
- Stenhede et al., Digitizing paper ECGs at scale, npj Digital Medicine (2026): the Ahus database
  (scanner 19.65 dB; phones 10-12 dB), Emory, 5.9 s on GPU and 16.8 s on CPU.
- Paper to Pulse (Hugging Face, uday-bhatia): 19.742 dB private, 24th of 1,425.
- Kaggle leaderboard and write-ups as in `docs/kaggle-insights.md` (read on Nov 28).
- Simulations in this plan: synthetic ECG (sum of Gaussians, 500 Hz) scored with the official Kaggle
  metric; indicative values.
