# Changelog

Notable changes of the package and of the repository. Every experiment and its numbers are in
[`docs/experiments-log.md`](docs/experiments-log.md); the write-ups in
[`solution-writeup/`](solution-writeup/) carry their own changelog.

## Unreleased

- **Classical grid recovery, guarded** (opt-in, `digitize_classical_robust`): the second geometry is used
  only when the first reading is poor and the paper is measurably bent. Replay of the whole-database
  runs: PM-ECG-ID +0.19 dB on 5,594 ECGs (93.2%), Kaggle +0.002 dB on 8,793 images (100%; -0.18 without the
  guard). `guard=False` restores the earlier behaviour. The default reader is unchanged.

- **The digitizer in the browser** (`web/`, `docs/web.md`): a static site that runs the hybrid
  reader with Pyodide and ONNX Runtime Web, nothing uploaded; CSV/JSON/WFDB, a redrawn printout and
  the traced page; PT/EN; built and deployed to GitHub Pages by `.github/workflows/web.yml`.
- `ecgdig/export.py`: CSV, JSON (metadata without arrays), WFDB (format 16) and the redrawn 3x4+1
  printout; the CLI writes its JSON with it. `column_runs` passes intp indices to `np.add.reduceat`
  (int32 on wasm32; the same type as before on 64-bit machines, readings md5-identical).

- **Default reading changed:** the beat registration across rows is off (`Config.row_register=False`;
  `True` restores it). Paired whole-database runs: PM-ECG-ID +0.26 dB on 3,283 ECGs (54.7%),
  Kaggle +0.03 dB on 3,510 images (39.9%), LITFL Einthoven closure 0.307 → 0.286. The golden
  outputs of the three cases on LITFL 0002 were regenerated; the other 20 are unchanged.

## 0.2.0 (2026-11-29)

The reading is unchanged (golden md5 identical on every case; A/B on the development sets in
`docs/experiments-log.md` §10).

- **Speed.** Per-call caches (`ecgdig/scope.py`): the readings of one page made inside one
  `digitize()` call share the rectification and ink maps, the row and page networks' outputs, the
  orientation evidence, the column alignment, the label and speed OCR, the paper mask and the pulse
  search. `Config.threads` (CLI `--threads`, default 1 in the library) runs the per-segment fits and
  the row network's strips in threads. Same machine (2 vCPU), same run, `threads=1`, against 0.1.0
  (705fa48): classical 156 → 134 s for 20 LITFL pages (−14%), hybrid 135 → 70 s for 4 pages (−48%),
  the signals md5-identical on every page; `threads=2` takes another −16% off the classical reader.
  Development sets on the GitHub runners (round 1): Kaggle −42% runner time, PM-ECG-ID −31% image
  time.
- **Tests.** 73 → 275 tests, 89% line coverage: functional sweeps with exact ground truth (every
  `Config` switch, page transforms, every layout of the library, LITFL pages), golden outputs of 23
  cases, also read with `threads=3` (now in the repository: `.gitignore` had kept them out), tiny ONNX stand-ins for every network, every
  training script for two CPU steps, the evaluators end to end on fake databases, reference
  implementations for the optimised functions, property-based tests.
- **Golden outputs, made reproducible.** They belong to the library versions pinned in
  `requirements/golden.txt` (OpenCV 5.0 → 5.1 alone moves them by up to 2.3 mV) and are md5-exact
  on the machine that made them; other CPUs flip near-tie choices, so CI checks their layouts and,
  on every push, reads the cases with the parent commit's reader on the same runner and requires
  the current reader to match it md5-exact.
- **Engineering.** ruff lint and format (with `.git-blame-ignore-revs`), pre-commit, CI on Python
  3.13 (golden environment) and 3.10 (newest releases) with a coverage floor and a lint job, packaging extras (`hybrid`, `bench`, `train`,
  `dev`), `ecgdig.__version__`, Makefile, contributing guide, PR template.
- Fixed: a cache hit that skipped the module switches (the page-network reading lost its network
  orientation; caught before release, tested in `tests/test_caches.py`).

## 0.1.0 (2026-11-12 – 11-28)

The classical reader and the hybrid reader (row network at 20 px/mm, page network, photometric
normalisation) as described in the write-ups v1.0; history in the experiment log.
