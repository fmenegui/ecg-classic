# Optional hybrid safeguards

The default API is unchanged. The interpolation fix applies to both readers. It only interpolates a crossing if its two intensities bracket the threshold. The other changes are opt-in.

```python
from ecgdig.exam import digitize_exam

pages = digitize_exam(
    ["input.jpg"],
    row_model="models/row.onnx",
    page_model="models/page_best.onnx",
    reliable=True,
)
for page in pages:
    print(page["layout"], page["reliability"], page["recovery"])
```

Pass all pages of one 12-lead exam in acquisition order. Use ordered=False for an unordered set. The expected lead count assumes an equal split across supplied pages. A three-lead rhythm strip or an incomplete set can trigger a review. The input paths only identify files. Neither case metadata nor a native signal enters selection.

## Decisions

1. A very light page with regularly spaced dark lines in both directions can obscure the trace. The optional grid removal checks contrast away from those lines before changing the image.
2. Independently look for a repeated column of rectangles. Check geometry, plateau, legs and spacing. Read gain from the median height in millimetres assuming a 1 mV calibration mark. Respect manual gain and a detected split-level pulse.
3. Mask invalid coordinates and isolated gross voltage excursions before limb fusion. Small gaps can still be interpolated. This flag is a reason for review, not a diagnosis.
4. Compare the initial geometry candidates and score the grid retry using the same quality terms. The selector penalizes incomplete named coverage, assumed duration, inconsistent horizontal scaling and outliers. The evidence includes the score contributions and an alert when both initial choices needed review. The signal is returned even when review is required. Review flags are heuristic and are not calibrated probabilities.
5. Use signals for the baseline comparison. signals_timed remains a separate field. Segment intervals can differ from the final support after masking.

## Fixed benchmark

The workflow pm19-reliability.yml reads the 19 conditions marked hard in [Supplemental Table 6](https://ars.els-cdn.com/content/image/1-s2.0-S0022073625000287-mmc2.pdf#page=6). It uses the original row-step1 and page-v3 release hashes. It splits each scenario into two CPU processes, joins the prediction manifests and only then opens reference cuts for scoring. Artifact output is metrics, decisions and hashes without images or waveforms. For a local replay with the original working directory structure, install the hybrid and bench extras. Put the release files in models as shown in the workflow. Use a fresh directory per scenario.

```bash
PM_RELIABLE=1 python benchmarks/pmcardio/full_recovery.py run work 42
python benchmarks/pmcardio/paired_reliability.py old_zips new_zips paired --metadata metadata.csv
```

The paired script expects scores-{part}.zip in each folder with 100 exams each. Use the metric artifacts from [the base run](https://github.com/fmenegui/ecg-classic/actions/runs/49057156823) and [the reliability run](https://github.com/fmenegui/ecg-classic/actions/runs/49834886825). The optional metadata.csv is only used after inference to obtain reference duration and expected layout. Supply it to reproduce zero-filled RMSE including failed leads. The RMSE without metadata averages only returned leads. The mean SNR counts a failure as 0 dB. The Kaggle-style score averages capped linear image ratios before converting to dB. A zero-filled failure can score higher than a poor returned trace. Check the combined proportion of failed leads or negative SNR, the strict 12-lead completion rate and the risk-versus-coverage table as well.

The bootstrap samples source IDs, keeping all conditions together. The sensitivity analysis omits the five inspected records. Neither population is a previously unseen external test. No model should be deployed on the basis of this development experiment.

## Optional synthetic training

The published ONNX files remain unchanged. Use the base row file verified in the workflow. The adapter stores only the final 144 kernel differences and the scalar bias difference. Rebuild it with export or refit it separately. The original experiment used PyTorch 2.8.0 on CPU and did not use a signal bank.

```bash
python hybrid/refit_row.py export
unset ECG_BANK
python hybrid/refit_row.py data
python hybrid/refit_row.py fit --adapter features/my_delta.json
python hybrid/check_peaks.py --adapter features/my_delta.json
python hybrid/refit_row.py export --adapter features/my_delta.json --out candidate/refit.onnx
```

The export needs onnx and onnxruntime. Fit additionally needs torch. Data draws 192 training, 32 validation and 64 held-out synthetic strips at distinct seeds. The first convolution through the last decoder block stays fixed. Training penalizes missed targets, with extra weight on steep slopes. Six epochs compete on validation cost only. The peak check matches local extrema of the same polarity within four horizontally doubled columns. It is a shape test, not a clinical QRS detector. This candidate is experimental. Do not replace the released weights automatically.
