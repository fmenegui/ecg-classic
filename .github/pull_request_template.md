## What and why

<!-- one paragraph; link the experiment-log line or issue -->

## Checklist

- [ ] `make lint` and `make test-fast` pass (CI runs the whole suite)
- [ ] the reading did not change: `make golden-exact` passes with the trained networks present,
      or the change of the reading is deliberate, measured and stated (golden outputs regenerated
      with `python tests/golden/make_golden.py --local`, said in the commit)
- [ ] a new stage, adapter, converter or duplicated list has its test
- [ ] runs are in `docs/experiments-log.md` (run id, card or pod, hours, USD, coverage, both metrics)
- [ ] a changed default, stage or headline result is in the write-ups (version, date, commit, changelog)
- [ ] no secret, Kaggle data or Kaggle-trained weight in the diff
