# Contributing

ecgdig reads paper ECGs of **any** layout, grid, device and page size. Every rule below exists
because breaking it once cost a result, money or a secret; `CLAUDE.md` holds the full list and
`docs/lessons.md` the stories behind it.

## Set up

```bash
python -m pip install -e ".[hybrid,bench,dev]" -c requirements/golden.txt   # make install-golden
                                                 # + ".[train]" (torch) for the training scripts
pre-commit install                               # ruff lint + format, YAML/TOML checks, infra rules
make lint test-fast                              # ~8 min on 2 vCPU
```

The trained default networks are not in the repository. For the golden cases that use them, put
`row_step1.onnx` (+ `row_step1.json`) and `page3.onnx` in a folder and point `ECGDIG_GOLDEN_MODELS`
at it (`docs/infrastructure.md` says where the runs that made them keep their artifacts).

## Layout

| Folder | What | Tests |
|---|---|---|
| `ecgdig/` | the reader: geometry, ink, structure, layout, tracking, fusion, quality; ONNX runners of the networks; `scope.py` (per-call caches) | `test_digitize_*`, `test_golden.py`, `test_caches.py`, `test_scope.py`, `test_equivalence.py`, `test_properties.py`, … |
| `hybrid/` | training data generators and training scripts of the networks; `hybrid/gpu/` drives RunPod pods from GitHub Actions | `test_hybrid_*`, `test_infra_rules.py` |
| `benchmarks/` | evaluators (PM-ECG-ID, Kaggle, LITFL, probe pages, other methods), metrics, comparisons, leaderboard | `test_benchmarks.py` and the `test_topsol_*` files |
| `kit/`, `kaggle/`, `scripts/` | print kit, Kaggle kernel, figures of the docs | `test_kit_kaggle.py`, `test_scripts.py` |

## Tests

- `make test-fast` skips the tests marked `slow` (the functional sweep over ~70 pages and the
  training scripts). CI runs everything on Python 3.13 in the golden environment and on Python
  3.10 with the newest releases of every dependency, both with a coverage floor.
- **Golden outputs** (`tests/golden/`): the signals of 23 fixed cases, checked three ways.
  - *Same machine, golden environment* (`make install-golden`, then `make golden` / `make
    golden-exact`): the library versions of `requirements/golden.txt` (recorded in
    `tests/golden/env.json`; OpenCV 5.0 → 5.1 alone moves the signals by up to 2.3 mV). The
    signals must agree within 1e-3 mV, md5-exact with `make golden-exact`. In another
    environment the comparisons skip and name the differing versions.
  - *CI, another CPU*: numpy, OpenCV and onnxruntime pick SIMD kernels per CPU and flip near-tie
    choices on pieces of a lead (up to 0.7 mV on 18% of a LITFL page), so only the layouts of the
    stored outputs must match there; the differences go to the job summary.
  - *CI, differential*: the parent commit's reader reads the same cases on the same runner
    (`ECGDIG_GOLDEN_CODE=<parent checkout> make_golden.py --out DIR`) and the current reader
    must match it md5-exact (`ECGDIG_GOLDEN_DIR=DIR`). This is the check that a change keeps the
    reading on any machine.

  Regenerate the stored outputs (`python tests/golden/make_golden.py --local`, in the golden
  environment) only for a deliberate change of the reading, and say so in the commit (CI then
  skips the differential check for that push); to move to new library versions, update
  `requirements/golden.txt`, install it and run `make_golden.py --local --new-env`.
- The optional networks run in tests as tiny ONNX models built by `tests/tinymodels.py` (no
  weights in the repository) or as oracle predictors (`test_digitize_functional.py`).
- A new stage, adapter, converter or copy of a list gets a test; an optimised function keeps a
  reference implementation in `tests/test_equivalence.py` that it must match exactly.

## Changing the reader

- **Speed-ups and clean-ups must not change the reading.** Measure with wall-clock timers per
  stage (profilers inflate Python-level calls), keep a change only when it shows over run-to-run
  noise, and prove equivalence with `make golden-exact` plus an A/B of the development sets (see
  `docs/experiments-log.md`, section 10).
- `@scope.memo` caches a function within one `digitize()` call. Use it only on pure functions:
  the result depends on the arguments (arrays compared by content) and on the module switches its
  `flags` callable returns; no side effects. The caller always gets its own copy.
- **Changes of the reading are experiments.** Look them up in `docs/experiments-log.md` and
  `docs/lessons.md` first; run them through `experiment.yml` on the development sets; a candidate
  becomes the default only after a paired whole-database run and the owner's ok. Log every run
  the day it ends (run id, card or pod, hours, USD, coverage, both metrics).
- Generic only: no fixed template, row positions or lead order. Ideas from the Kaggle challenge
  (one fixed sheet) are adopted only in a layout-free form and judged on PM-ECG-ID and LITFL.

## Data, secrets, money

- Never commit or publish Kaggle competition data, Kaggle-trained weights, PM-ECG-ID or LITFL in
  training sets, keys or tokens. Pods get only the Kaggle token, and only when they read Kaggle data.
- GPU work runs on cheap cards (≤ 0.5 USD/h) after `env-check.yml` and a 10-20 min smoke test;
  evaluations prefer the free GitHub runners. `CLAUDE.md` has the budget rules.

## Commits and branches

- Work on `r4`; `main` is kept equal (`git push origin r4 && git push origin r4:main`).
- Imperative, specific subjects ("Speed: …", "Tests: …", "Docs: …"); the body says what changed in
  the reading (usually: nothing, golden md5 identical) and how it was checked.
- Formatting-only commits go into `.git-blame-ignore-revs`.
- Notable changes go into `CHANGELOG.md`; the write-ups (`solution-writeup/`) are versioned with
  the commit they describe.

## Package releases

See [Publishing ecgdig to PyPI](docs/releasing.md) for package checks and the manual release process.
