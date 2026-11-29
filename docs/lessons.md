# Lessons: what worked, what did not, and the mistakes not to repeat

Collected from Nov 12-20, 2026. Each item names the evidence; details are in
[`experiments-log.md`](experiments-log.md), [`archive/evaluation-and-roadmap.md`](archive/evaluation-and-roadmap.md),
[`runpod-troubleshooting.md`](runpod-troubleshooting.md) and [`results/`](results/).

## 1. Method: what worked

| What | Evidence |
|---|---|
| Classical geometry from the grid (Fourier phase, unwrapping, homography, 5 mm cell field, line-by-line snapping) | sub-millimetre rectification; 0001 at 25 dB; scans 0.02-0.05 mm |
| Layout by hypothesis and verification (OCR, separator marks, Einthoven/Goldberger residual, duplicates) | format right on 92-95% of Kaggle images; 74-75% of PM single-page ECGs |
| Fixing the measurements under the format, not the format decision | layout oracle (Nov 16): forcing the printed format did not raise the mean (7.91 → 7.91); the wrong pages fail in rows, pulses, gain and origin |
| A learned row network inside the classical pipeline (fuse mode) | PM 8.52 → 9.41 (rowphoto) → 9.46 (rowreal) → 9.71 (rowheavy), whole database |
| Training on real Kaggle strips, split by record | holdout gain equal to train-record gain (no memorisation); rowheavy3e +0.53 dB on the Kaggle dev holdout |
| Rendering photos with their exact geometry, then rectifying with the exact inverse field | first network that helped on real photos (rowphoto) |
| `--reuse` of rendered pages | 2× (page) and 6× (dewarp) more steps per dollar |
| Page network as a second reading with selection | PM +0.5 dB (9.45 → 9.94), once the rhythm-strip margin stops it costing Kaggle |
| Error decomposition by oracles | showed shape, not layout or time, is the remaining Kaggle error |
| Paired whole-database runs for every decision | small samples misled twice (dev20 → dev21: +0.5 on 120 ECGs, 0 on the database; 18 images promised +2.1 dB, the database gave +0.10) |

## 2. Method: what did not work, or not yet

| What | Evidence | Status |
|---|---|---|
| Ink network as a full replacement of the classical ink map | Kaggle 135: 16.76 vs 18.70 dB | used only as a second reading |
| A patient beat template as a global prior | −0.1 to −0.9 dB | dropped |
| Cubic/Akima interpolation of the read samples | 25.0 → 17.8 / 24.6 dB | dropped: amplifies sample noise |
| Grid phase network v3 | PM 8.53 → 8.63 on 85% | off |
| Pulse-column gain | PM 9.56 → 9.55 | neutral, kept |
| Page network alone (no selection) | PM 9.45 → 8.94 | only with selection |
| Page selection without a rhythm margin | Kaggle −0.31 dB: 384 clean pages lost the rhythm strip | margin 0.5 added |
| Dewarp network (v1, v2) | local error 2.9 mm, needs < 1 mm; zero effect on Kaggle | keeps training; judged on PM photos |
| Per-lead oracle of local time drift as a guide | inflated (+1.2-1.5 dB per type) by fitting noise; the geometric part is +0.3-0.45 | use the shared oracle |

## 3. Evaluation: mistakes and the rule each one left

1. **Too small samples.** The 120-ECG and 18-image samples disagreed with the database by
   0.5-2 dB. *Rule:* decide on whole-database paired runs, or on the fixed development sets of the
   leaderboard, confirmed on the whole database before adoption.
2. **A component that never ran was measured as "no effect".** Dewarp v2 needed torch, which the
   evaluation hosts lack; every reading failed silently. *Rule:* a change of exactly 0.00 dB is a bug
   until the per-image fields (`dewarp`, `select`, errors) show it ran.
3. **The validation metric picked the wrong checkpoints.**
   - Page: the row count was measured before ecgdig's filters, so it scored fragments.
   - Dewarp: the raw coordinate error included global shifts that ecgdig removes.
   - Row: the best checkpoint was chosen by mask IoU, not by the trace error.

   *Rule:* the validation must measure what the digitizer uses (fixed Nov 19-20).
4. **An oracle that also fits noise overstated a lever.** *Rule:* calibrate every oracle on a case
   with no error of its kind (noise only) before reading its gain.
5. **The external converter for the 2nd-place solution misplaced 10 of 12 leads**, found by an
   outside review. *Rule:* every adapter gets a synthetic round-trip test (now
   `tests/test_topsol_to_npz.py`).
6. **One holdout list was truncated** (8 of 15 local records in the real-strips builder). *Rule:*
   one test checks that all copies agree (`tests/test_holdout_lists.py`).
7. **Comparing our local CV to the leaders' private score.** Different images, and the leaders saw
   ~4 dB CV-to-private drops. *Rule:* the only direct comparison is the same images (our dev sets
   with their code) or a submission to the hidden test.

## 4. Infrastructure: what worked

- GitHub Actions as the free orchestrator: 20-shard evaluations and the merge cost nothing.
- One pod per run, terminated by the run in every case.
- The balance guards. After they were added, no run was lost to a zero balance.
- Checkpoint copies every 30 min; `init_run` chaining across the 6 h limit.
- Live pod logs (`podlog.sh`) and heartbeats. They found the single-stream bottleneck of the strips
  builder within minutes.
- `dc-probe.yml`: cents to settle "is it the data center, the volume or the image".
- The development leaderboard: one command per experiment, one table.

## 5. Infrastructure: mistakes (about 28 of ~53 USD lost, Nov 16-20)

| Mistake | ~USD lost | Rule |
|---|---|---|
| Expensive GPUs (4090, L40S) for a CPU-bound generator | 5 | cost per step, cheap cards only |
| Balance reached 0 with several pods running | 7 | guard per pod + check the sum before a batch |
| Pods that never answered (EUR-IS-1 volume) kept for an hour or more | 6 | give up after 35 min; probe the data center |
| Job lost at GitHub's 6 h limit | 1.7 | follower stops at 340 min and uploads |
| Evaluations killed by `max_hours` (page/dewarp read twice) | 7 | estimate time from a previous run; `pm_hours` |
| 32 vCPU to download; single-stream downloads | 2.4 | 4 vCPU prefills; parallel readers |
| Diagnosing by changing the infrastructure (image swap) instead of probing | Kaggle part of several benchmarks | one variable at a time, cheap probe first |
| A pod listing printed to a public log | 0 (security) | never list pods or print environments |

## 6. Process

- **Write the result down the day it is measured,** with coverage and both metrics. The docs had
  fallen behind the code by Nov 20 and an outside review quoted stale numbers.
- **Every adapter, converter and list copy gets a test.**
- **State GPU, hours and cost for every training** and keep the total visible.
- **Smoke-test any new data path for 10-20 minutes before a 5 h run.**
- **Read the first heartbeat lines of every new kind of pod job.**

## 7. Nov 26-28: what the last week added

| What happened | Cost | Rule |
|---|---|---|
| Three pods on the network volume ecgdig-data3 kept answering through the proxy with an empty status and a NUL-padded log after the volume failed (~23:17 UTC Nov 27); the follower only treated `running` as stallable | ~7.8 USD, 3 trainings | stall check on any status; NUL bytes stripped before measuring the log (`hybrid/gpu/runpod_ctl.py`, tested) |
| Every pod with a network volume mounted stopped answering (ecgdig-data, -data2, -data3), pods without one answered everywhere | | volume-free path: the PTB-XL bank rebuilt on the pod in ~4 min; `volume_name` input that never creates a volume |
| Whole-PM run with the Wiener restoration lost 134 padding pages to MemoryError (complex128 FFT of 6,960 x 4,640 pages) | a whole run | single-precision FFT; whole-database runs catch what dev sets miss |
| The beat registration across rows sheared real pages (LITFL 0002: I 24 ms late, III 32 ms early) | -0.35 dB on PM dev | cross-lead checks without ground truth (`benchmarks/litfl/crosslead.py`) find timing errors; morphology-dependent QRS instants are not a time reference |
| QRS alignment of every lead to the median QRS instant (`QRS_ALIGN`) | -2.83 dB PM dev | same: the steepest slope falls at different instants in different leads |
| Longer training of page v4 on harsher degradations: step 9,000 +0.12, full run -0.09 | ~1.9 USD | keep the best validation checkpoint and benchmark it; more steps are not always better |
| A learned restorer (U-Net) lost to the classical Wiener restoration on blur (-0.57 vs +0.88) | ~1.9 USD | try the classical version first |
| The Kaggle write-ups (all 21 read on Nov 28) agree on three things we lacked: a column-wise distribution loss, training on imperfect rectification, and aligning leads in time before any Einthoven blending | | `docs/kaggle-insights.md` |
| A test sweep over the layout library (Nov 28) showed 12x1 pages read ~16 ms late on every lead, and three layouts named wrongly, none of which a benchmark had flagged | | functional tests with exact ground truth on every layout find what the benchmarks average away |
| cProfile put the tracker at 6 s and the word classifier at 4.6 s of 52 s; timed without the profiler they were 1.4 s and 2.7 s of 34 s; the real cost was the analysis-by-synthesis fit (38%) | | time stages with plain wall-clock wrappers before optimising; profilers inflate Python-level calls |
| The hybrid read every row twice with the row network (`page_select`: classical and page-network readings of the same rectified page find the same rows) | half the hybrid time | per-call caches of pure computations keyed on their inputs: −46% with md5-identical outputs |
| A cache hit returned before the module switches were set, so the page-network reading lost its network orientation; the golden outputs did not catch it (none of their pages needs it) | | a cache must not skip side effects; test the side effects (`tests/test_caches.py`) as well as the outputs |
| Buffer reuse and index caching in the synthesis fit: no measurable gain (±5% run-to-run noise on 2 vCPU) | | measure A/B on the same inputs, several times, before keeping an optimisation; drop what does not show |
| The golden outputs were never in the repository (`.gitignore`'s `*.npz`), and the golden test skipped a missing file, so CI passed while comparing nothing (Nov 29) | | a reference file that is missing fails the test; check `git ls-files` for every new kind of data file |
| A test run broke (missing tiny model, wrong page chosen) because another command deleted the pytest temporary directory while it ran | a rerun | never clean shared temporary directories while tests run; a fallback that hides a missing model makes the failure look like a code bug |
| Once the golden outputs were in the repository, CI failed 25 of them: the runners installed OpenCV 5.1, numpy 2.5.5, Pillow 13 and onnxruntime 1.32, the outputs had been made with 5.0 / 2.5.3 / 12.3 / 1.29; OpenCV alone moved the signals by up to 2.3 mV (a 12x1 page) | | reference outputs belong to an environment: pin it (`requirements/golden.txt`), record it next to the outputs, and make a different environment a named skip locally and a failure in CI |
| The next CI runner (another CPU, same library versions) differed from the stored outputs on 14 of 23 cases (up to 0.7 mV on 18% of a LITFL page); layouts all equal | | a reference output proves equivalence only on the machine that made it: compare old and new code on the same machine (CI's differential check), keep stored outputs for structure and drift |
