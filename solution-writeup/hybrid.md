# ecgdig hybrid: small networks inside a classical reader

| Write-up | Date | Code described | Default models | Status |
|---|---|---|---|---|
| v1.3 | 2026-11-29 | commit `1361c96` (branch `r4` = `main`) | row network "step 1" (run 45935753835), page network v3 (release `page-v3`); beat registration across rows off | current |

> **TL;DR.** The classical reader ([`classical.md`](classical.md)) keeps the page structure, the
> geometry and the physiology; small U-Nets replace or inform single stages: a **row network** that
> reads the signal height of each row strip at 20 px/mm, a **page network** that proposes rows,
> columns and lead names, a **photometric normalisation**, and "read twice, keep the better" choices.
> Every network is trained on generated pages from PTB-XL signals (plus real Kaggle strips for the
> row network); none sees PM-ECG-ID or LITFL. Two weeks took PM-ECG-ID from 8.51 to ~11.9 dB
> (PMcardio 14.48) and the Kaggle hidden test from 13.03 to 13.69 dB, while still reading layouts the
> Kaggle winners cannot read.

![architecture](figures/h1_architecture.png)

---

## 1. Design principle

The Kaggle winners learned the whole page in one frame: rectify onto the ecg-image-kit sheet, then
regress four rows at fixed places. That is precise (23 dB) and brittle (0 dB on other templates,
[`classical.md` §8](classical.md#8-what-generality-buys-and-what-it-costs)). We keep the classical
skeleton, which already finds any layout, and let networks improve the stages where pixels decide:
the trace height inside a row strip, and the evidence for rows, columns and names. A network output
never overrides the structure blindly: the page is read with and without it and the reading with the
better score is kept.

## 2. The row network (the main gain)

![row network](figures/h2_row_network.png)

- **Input:** a 512 px strip around each row of the rectified page, stretched to **20 px/mm across**
  (`xup = 2`, from the model's `.json` sidecar). Reading at 10 px/mm caps a column reading at 26.6 dB
  even on a perfect page; at 20 px/mm the ceiling is 32.9 dB.
- **Output:** per pixel, the probability that the signal height passes there. **Label:** at most 2 px
  per column, the height split between the two pixels it falls between (sub-pixel), trained with BCE
  and a high positive weight. **Decoding:** centroid within ±3 px of each column's peak.
- **Architecture:** U-Net with a ResNet34 encoder (segmentation-models-pytorch), exported to ONNX and
  run on CPU in 2,048-px tiles with 256 px of context.
- **Use:** `row_mode="replace"`: the network's height replaces the classical centre line; the
  classical one stays where the network has no answer.

![training data](figures/h3_training_data.png)

**Training data, in the order the gains came:**

| Version | Data | Gain (paired run) |
|---|---|---|
| rowphoto (Nov 17) | synthetic strips + rendered photos rectified with their exact field | PM whole 8.52 → 9.41 dB |
| rowreal (Nov 18) | + 35% real strips from the Kaggle training images (holdout records excluded, labels fitted with the known signal) | Kaggle holdout +0.46 |
| rowheavy3e (Nov 20) | heavier degradations, longer training | Kaggle dev holdout +0.95 over 3c |
| rowx2real (Nov 25) | 20 px/mm across, real strips relabelled at 20 px/mm | PM whole +0.88, Kaggle dev +0.54 |
| **step 1 (Nov 26, default)** | + 25% strips of 20,000 **ecg-image-kit pages with exact labels** (matplotlib's pixel convention: the polyline at plotted pixels − 0.5) | Kaggle whole **+1.26**, PM whole +0.29; clean renders (0001) +2.0 |

What did not help: more of the same real strips (rowheavy4, 2.5x: neutral), a larger encoder at the
same budget (ResNet50 from ImageNet: −0.41 on PM dev), heavier blur and 1/32 resolution in training
(rowheavy6, partial: −0.19).

## 3. The page network

A U-Net on the rectified page at 4 px/mm predicts baselines, lead changes and 13 classes (12 lead
names + pulse). Its rows and columns become one more structure hypothesis; the page is read with the
classical structure and with the network's, and the reading with the higher score is kept (internal
quality + limb closure, with margins for "same layout" and for dropping a rhythm strip). Trained on
synthetic pages of every layout with distractors (v2) and twice the steps (v3, names 97.8%).
Page v3 + the photometric normalisation took PM-ECG-ID from 9.69 to 10.43 dB on the whole database.

## 4. Photometric normalisation and restoration

- **Photometric normalisation (default since Nov 21):** pages whose grey levels span less than 100
  of 255 are stretched between the 0.5th and 99.5th percentiles and gamma-corrected (paper at 0.92,
  gamma ≥ 0.35); on white pages with a faint grey pen the brightest channel is stretched (the pen
  turns black, the red grid stays). PM contrast +2.87 dB, brightness +0.83, faint pen +0.10.
- **Restoration (candidate):** Wiener deconvolution with the blur measured from the steepest
  gradient, for pages blurred more than 2 px; upscale of pages under 1,600 px. The page is read
  restored and original and the better reading kept: PM dev +0.16 (blur +0.91, resolution +0.30). A
  learned U-Net restorer was worse than the classical one on blur (−0.57).

## 5. Results

![progress](figures/h4_progress.png)

*Each point is a whole-database paired run against the previous default (coverage in the table
below); the Kaggle hidden-test scores are official late submissions (CPU kernel, 9 h, networks while
the time allows, then classical).*

| Benchmark | ecgdig hybrid (current default) | Coverage | Reference |
|---|---|---|---|
| PM-ECG-ID whole database, PM SNR | 11.56 dB (registration on: 11.31 on the same ECGs); 56-scenario mean 12.01 | 3,283 of 6,000 ECGs (54.7%; both runs stopped at the 6 h job limit) | PMcardio 14.48 dB |
| PM-ECG-ID development set | 11.77 dB, PCC 0.763, 9.4% leads failed (registration on: 11.42) | 300 of 6,000 (5%) | classical 9.41 |
| Kaggle training images, official metric | 19.60 dB, holdout records 19.36 (registration on: 19.57 / 19.34 on the same images) | 3,510 of 8,793 (39.9%) | classical 17.58 |
| Kaggle development set | 19.53 dB (holdout 18.97; registration on: 19.46) | 540 of 8,793 (6.1%) | |
| Kaggle hidden test | **13.69 private** / 13.17 public (Nov 27 default, registration on) | ~1,000 hidden images | classical 13.03; 1st place 23.33 |
| LITFL (102 real pages, structure only) | layout 91-92%, all structure right 87-88%, coverage 0.994 | 102 of 102 | hand-reviewed reference |

Local Kaggle numbers are on training images and are not comparable with the leaders' private score.

![ablation](figures/h5_ablation.png)

## 6. Against other open digitizers

![other methods](figures/h6_other_methods.png)

- **Open-ECG-Digitizer** (Ahus-AIM; generic U-Net + geometry + 13 layouts): PM dev 4.41 dB with 24.7%
  of the leads failed; probe pages 10.83 dB mean; it needs lead names (K4/E1 ~1 dB).
- **ECG-Digitiser** (PhysioNet Challenge 2024 winner, nnU-Net): on LITFL's ~1,200 px pages the
  segmentation is empty on 97 of 102; scaled to its 2200 x 1700 training size it reads 79, but its
  vertical baselines come from fixed ratios of the Challenge page and the signals are unusable
  (correlation with our reading ~0).
- **Kaggle 2nd and 3rd place** (hengck23 base): 27-30 dB on their own sheet, 1 of 300 PM-ECG-ID
  pages read.

## 7. Where the gap to PMcardio is

![gap](figures/h7_gap_to_pmcardio.png)

We are ahead on the 12 easiest scenarios and behind by 2.2 dB on the middle 29 and 5.9 dB on the
hardest 19. The middle scenarios lose mostly on **structure** (20-45% wrong layouts; worth ~1.3 dB
of the 60-scenario mean); the hardest ones on the **trace itself** on blurred, low-resolution and
crumpled pages, even with the right layout. Assisted inputs (format, speed, gain given) explain at
most 0.2 dB of PMcardio's lead.

## 8. Next (from our runs and a full read of the Kaggle write-ups)

1. **Row registration off: done, the default since Nov 29** (PM dev +0.35; LITFL closure better on
   every page group). Whole databases (both runs hit the 6 h job limit): PM +0.26 dB on 3,283 ECGs
   (54.7%), Kaggle +0.03 on 3,510 images (39.9%).
2. **Column-wise distribution loss** for the row network (softmax over the height with a Gaussian
   target, CE or JSD, plus a signal-level loss through a soft-argmax): +1 dB for Kaggle's 8th place.
3. **Geometry jitter** when cutting the training strips (5th, 8th, 9th, 12th, 21st: training on
   imperfect rectification beats training on perfect rectification).
4. **Flip TTA** of the row network: mixed (PM dev +0.11, Kaggle dev −0.06) at twice the row network's time; off.
5. **Post-correction network** after extraction (27th place +0.4-0.6 dB; 24th: cross-row attention
   learns Einthoven) to fill failed leads and fix row timing.

Details: [`docs/kaggle-insights.md`](../docs/kaggle-insights.md), [`docs/litfl-analysis.md`](../docs/litfl-analysis.md).

## 9. Infrastructure and cost

Trainings run on rented cheap GPUs (≤ 0.5 USD/h: RTX 3090, A5000, 4000 Ada, A4500) launched from
GitHub Actions; evaluations run on free GitHub runners (20-42 shards). The step-1 row network cost
~1.9 USD (3.75 h on an RTX 3090). About half of the November spend went to runs that produced
nothing (network volumes that stopped answering, data waits, a 6 h limit); the safeguards are in
[`docs/runpod-troubleshooting.md`](../docs/runpod-troubleshooting.md) and enforced by tests.

## 10. Reproduce

```bash
pip install -e . onnxruntime
python -m ecgdig ecg.jpg -o out --row-model row.onnx --page-model page.onnx   # or Config(row_model=..., page_model=...)
gh workflow run gpu-train.yml ...     # trainings (docs/infrastructure.md)
gh workflow run pmcardio.yml -f per_scenario=5 -f row_model_run=<run> -f page_model_run=<run>
ECGDIG_ROW_MODEL=row.onnx ECGDIG_PAGE_MODEL=page.onnx python solution-writeup/make_figures.py
```

Released weights trained without Kaggle data: page v1-v3 and dewarp v1-v2 in `fmenegui/ecgdig-models`.
Weights trained on Kaggle strips are not released.

## Tests and speed (v1.2)

`pytest tests` (275 tests, 89% line coverage) reads synthetic pages with exact ground truth under every `Config` switch, every library layout and real LITFL pages, runs the optional networks as tiny ONNX stand-ins, trains every network script for two CPU steps, runs the evaluators on fake databases, tests every optimised function against the original kept in `tests/reference.py`, and checks properties of the metrics and of the lead algebra with hypothesis. `tests/test_golden.py` stores the signals of 23 fixed cases, six of them read again with `threads=3`; a change meant to keep the results must keep their md5 (`ECGDIG_GOLDEN_EXACT=1`). Against 0.1.0 (commit `705fa48`), on 2 vCPU in the same run, the default hybrid reading (row step 1 + page v3) takes 70 s for 4 LITFL pages instead of 135 s (−48%): within one call, the classical and the page-network readings share the rectification, the ink maps, the row network's strips, the page network's maps and the pure stages they both repeat (`ecgdig/scope.py`), and the orientation check reuses the evidence of the first reading. With `threads` > 1 the row network reads all rows' strips at once and the segments are fitted in parallel. The signals are md5-identical on every page and on all 23 golden cases.

## Changelog

| Version | Date | Commit | Change |
|---|---|---|---|
| v1.0 | 2026-11-28 | `7baf9b1` | first write-up |
| v1.1 | 2026-11-29 | `76b68b8` | speed-ups with identical outputs (per-call caches); test suite with golden outputs ("Tests and speed"); next steps updated (registration off on the whole databases, flip TTA mixed) |
| v1.2 | 2026-11-29 | `c444256` | speed round 2 (per-call memo of repeated pure stages, threaded row strips and fits); 275 tests, 23 golden cases; timings against 0.1.0 in one run |
| v1.3 | 2026-11-29 | `1361c96` | new default: beat registration across rows off; results table, next steps and figures updated |
