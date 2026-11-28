# Solution write-ups

Kaggle-style descriptions of the two readers, with figures:

| Write-up | What |
|---|---|
| [`classical.md`](classical.md) | ecgdig classical: computer vision, dynamic programming and physiology, no trained model |
| [`hybrid.md`](hybrid.md) | ecgdig hybrid: the classical skeleton with a row network, a page network and two-reading choices (the default) |

Each write-up starts with a table: **version, date and the commit of the code it describes**, and
ends with a changelog.

## Keeping them current (rule, also in `CLAUDE.md`)

Whenever a default, a stage of the method or a headline result changes:

1. update the numbers in [`results.json`](results.json) (every value comes from `docs/experiments-log.md`);
2. regenerate the figures: `ECGDIG_ROW_MODEL=<row.onnx> ECGDIG_PAGE_MODEL=<page.onnx> python solution-writeup/make_figures.py`
   (the example page is synthetic, made by `ecgdig.synth`; no benchmark image is published);
3. edit the text of the write-up the change touches;
4. bump the version, set the date and the commit of the code described (the last code commit before
   the write-up commit), and add a changelog line.

`tests/test_writeup.py` checks that both write-ups carry a dated version line with a commit that
exists, a changelog, and that every figure they show exists.
