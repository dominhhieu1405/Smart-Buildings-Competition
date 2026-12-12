# VietPlusV10 — 46-test, 30-day feedback

All 46 tests ran for 30 days (8640 steps) with 0 errors, on the same runner and split used for V8 and V9. The per-test numbers are in `V10_vs_V9_V5_HBD_all46_30d.csv`.

## Summary

| Group | V10 | V9 | V5 | HBD | V10 vs V9 | V10 vs V5 | Wins / losses vs V9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train30 | **0.006612** | 0.006633 | 0.006645 | 0.006657 | −0.31% | −0.50% | 20 / 5 |
| hard16 | 0.011887 | 0.011912 | 0.012015 | **0.011761** | −0.21% | −1.07% | 13 / 2 |
| unseen-building stress (6, inside hard16) | **0.005982** | 0.006003 | 0.006062 | 0.005983 | −0.36% | −1.32% | 4 / 1 |
| all 46 | 0.008447 | 0.008469 | 0.008513 | 0.008432 | −0.26% | −0.78% | 33 / 7 |

The predicted Kaggle score, using the measured ratio LB/train30 = 1.415 (V5 scored 0.00940 for real), is **V10 ≈ 0.00936** against V9 ≈ 0.00939.

**V10 is the first version that beats V9 consistently.** It wins 33 of 46 tests, and its worst regression is only +0.98% (`train_7/phoenix_3`). Every climate improves:

| Climate | Mean change vs V9 |
|---|---:|
| denver | −0.85% |
| atlanta | −0.64% |
| fairbanks | −0.55% |
| minneapolis | −0.22% |
| singapore | −0.21% |
| phoenix | −0.12% |

## Where it helps and where it hurts

- **Best gains:**
  - `train_5/denver_3` −2.05%
  - `stress_6/fairbanks_6` −1.76%
  - `stress_5/atlanta_7` −1.47%
  - `train_2/denver_8` −1.40%
  - `train_1/denver_7` −1.32%
  - `train_4/denver_2` −1.26%
  - `train_8/atlanta_1` −1.26%

  These are mostly mild-cold mornings, where the JIT heating ramp (upgrade 3) and the shorter deep-gap lead (upgrade 2) cut both comfort and night cost.
- **Regressions:**
  - `train_7/phoenix_3` +0.98%
  - `train_7/denver_5` +0.50%
  - `train_7/minneapolis_1` +0.43%
  - `stress_3/phoenix_5` +0.30%
  - `train_8/phoenix_4` +0.21%

  In every case the comfort penalty went up: phoenix_4 0.00003 → 0.00008, phoenix_5 0.00003 → 0.00008, minneapolis_1 0.00069 → 0.00093.
  - For the hot ones, the likely cause is cooling gain 0.85 (upgrade 1): the controller under-predicts how much cooling it gets and lets the zones run warm.
  - For `train_7/minneapolis_1` (t0 −8 °C, which is above the 253 K Arctic cutoff), the shorter lead lets the morning arrive cold.

  One idea: keep the full 3 h lead whenever the mean overnight gap is above 12 K, regardless of outdoor temperature.
- The datasheet's 7-day `train_1/phoenix_5` −2.53% does not carry over to 30 days. On 30 days that test is about flat. Treat 7-day numbers as noisy.

## Hybrid with HBD (nmindui / Nam Phan): no longer worth it

The hybrid picks HBD once at step 0 when the outdoor temperature at the start, t0, is below a threshold. Against V9 it gave train −0.19% and hard −1.46%. Against V10:

| Threshold | train30 | hard16 |
|---|---:|---:|
| oracle (per test) | −0.35% | −1.28% |
| t0 < −2 °C | −0.16% | −0.89% |
| t0 < 8 °C | +0.08% | −1.28% |

Train no longer improves, mainly because of `train_8/fairbanks_8`, where HBD is +2.98% worse. V10 alone is the better choice.

## Submission notes

- **The notebook in the pack does not work for evaluation.** It runs `submission.py` with `subprocess`, and the file has no `__main__` block, so the controller never gets imported. Package it the same way as V5 and V9, so that the grader imports `submission.py` from the notebook or Dataset.
- The file is 867 KB and its only base64 is the embedded weights, the same as V9.
- The licence and credit header has been kept.
