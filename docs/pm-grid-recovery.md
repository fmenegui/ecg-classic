# Recovering distorted grids and split ECGs

## Paired development results

The [selection](../benchmarks/pmcardio/pm90.txt) covers 90 distinct ECGs, 100 pages and
1,080 lead cuts from [PM-ECG-ID](https://zenodo.org/records/13617673). Each of six
scenarios contributes 15 recordings. The same recordings are scored in every row.

| Reader | Recovery | Mean SNR (dB) | Mean PCC | Failed leads |
|---|---|---:|---:|---:|
| Classical | Standard | 9.70 | 0.719 | 75 |
| Classical | Independent pages | 11.86 | 0.842 | 34 |
| Hybrid | Standard | 11.74 | 0.739 | 84 |
| Hybrid | Independent pages | 13.86 | 0.874 | 17 |
| Hybrid | Ordered pages | **13.98** | **0.884** | **3** |

The largest change came from recovering difficult pages. Across the 30 bent and
crumpled recordings, hybrid SNR rose from -1.23 to 4.93 dB before the ordered pass.
The reader retries weak grids using both the 1 mm and 5 mm lines to estimate local
paper deformation. It also changes pulse handling, the synthesis fit on retries and
candidate selection. The comparison measures their combined effect.

The ordered pass reread five pages in three recordings. It recovered 14 additional
lead cuts, five of which still had negative SNR. Coverage alone can overstate fidelity.
Severe creases remain difficult. After ordered recovery, mean SNR was 5.92 dB on
bent pages and 4.38 dB on crumpled pages.

These results are retrospective. The subset was used during development and covers
only six of the 60 scenarios. Comparisons with whole-database scores, other datasets
or hidden leaderboards require a separate matched evaluation. For this release we
rescored saved recovery predictions and checked fresh inference against the saved
traces and segment boundaries on five ordered retries and one complete hybrid page.

## Using the reader

Pass a list of paths or OpenCV BGR images from one exam, including for a single page.

```python
from ecgdig.exam import digitize_exam

one = digitize_exam(["scan.jpg"], ordered=False)[0]
pages = digitize_exam(
    ["page0.jpg", "page1.jpg"],
    row_model="models/row/trace_seg.onnx",
    page_model="models/page/page_best.onnx",
)
for page in pages:
    print(page["layout"], page["leads"], page["fs"], page["recovery"])
    traces_mv = page["signals"]
```

Omitting both models enables [classical recovery](classical-recovery.md).
The [hybrid reader](lattice-clock.md) can select a classical retry. Neither mode
requires training. Use separate processes for concurrent requests because some
settings are process-global.

Ordered recovery expects a complete exam in standard limb-first order. When the
first page indicates a supported sequence of two or four pages, the reader retries
conflicting layouts classically with the expected lead group. A failed retry keeps
the previous result. An incorrect first page can propagate errors. Pass
`ordered=False` for missing pages, uncertain order or nonstandard formats.

Each row of `signals` corresponds to the same index in `leads`. Preserve NaNs as gaps.
The separate `signals_timed` estimate can lose samples at the boundaries. All SNR
results above use `signals` with the repository's reference alignment. They do
not measure the accuracy of the optional timing correction.

## Reproduction

Run from the repository root. The model download script uses the GitHub CLI.
Keep the row model's `meta.json` beside it so that the reader uses `xup=2`.

```bash
python -m pip install -e '.[hybrid,bench]'
bash benchmarks/fetch_model.sh release:row-step1 models/row
bash benchmarks/fetch_model.sh release:page-v3 models/page
python benchmarks/pmcardio/fetch.py --out data/pm90 --ecgs "$(cat benchmarks/pmcardio/pm90.txt)"
```

For the standard baselines, run the existing evaluator with the same selection.

```bash
data=data/pm90
base=(python benchmarks/pmcardio/eval_pm.py --root "$data/visual_data" --gt "$data/final_data/data" --meta "$data/final_data/metadata.csv" --list "$data/sel.csv" --jobs 1)
"${base[@]}" --out results/pm90-standard-classical
"${base[@]}" --out results/pm90-standard-hybrid --config row_model=models/row/trace_seg.onnx --config page_model=models/page/page_best.onnx
```

For the three recovery runs, use fresh output directories.

```bash
runner=(python benchmarks/pmcardio/recovery.py --data data/pm90)
models=(--row-model models/row/trace_seg.onnx --page-model models/page/page_best.onnx)
"${runner[@]}" --independent --out results/pm90-classical
"${runner[@]}" "${models[@]}" --independent --out results/pm90-hybrid-independent
"${runner[@]}" "${models[@]}" --out results/pm90-hybrid
```

The recovery runner groups and orders pages using metadata. The reader sees images
in order, without reference waveforms, format labels or record-specific rules.
The runner writes predictions and their SHA-256 hashes before opening the reference
cuts. It checks the hashes before scoring. Keep the printed manifest digest for auditing.
Use `python benchmarks/pmcardio/recovery.py --data data/pm90 --out results/pm90-hybrid --rescore`
to verify and score the stored pages again.

Inspect `summary.md` and `summary.json` for the ALL row and scenario means. The
[PM evaluator](../benchmarks/pmcardio/eval_pm.py) assigns 0 dB and PCC 0 to failed
leads, including missing leads and those below 50% coverage. The table uses the
12 lead cuts per exam. Separate rhythm strips are excluded.

## Model fingerprints

| File | SHA-256 |
|---|---|
| row/trace_seg.onnx | `d01514f4d9e566ef5ca15887c77c81aa3af534186960b14059dd12b78905aeec` |
| row/meta.json | `62271f73d234edccd45daf6d6555b9b81b9ef7ad4a947bc9602990b9709a86c3` |
| page/page_best.onnx | `0a0aa97969372e80e9add238981d54e057a430316d23df2fdc2fec8d977d086e` |
