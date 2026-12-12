# VietPlusV11 — 46-test, 30-day feedback

I ran all 46 tests for 30 days each (8640 steps) on the same runner as V9 and V10. All 46 finished with 0 errors. The per-test results are in `V11_vs_V10_V9_all46_30d.csv`.

## Summary

| Group | V11 | V10 | V9 | V11 vs V10 | V11 vs V9 | Wins / losses / ties vs V10 |
|---|---:|---:|---:|---:|---:|---:|
| train30 | 0.006613 | **0.006612** | 0.006633 | +0.02% | −0.30% | 4 / 7 / 19 |
| hard16 | 0.011899 | **0.011887** | 0.011912 | +0.11% | −0.10% | 2 / 5 / 9 |
| unseen-building stress (6, inside hard16) | **0.005968** | 0.005982 | 0.006003 | −0.22% | −0.58% | 2 / 0 / 4 |
| all 46 | 0.008452 | **0.008447** | 0.008469 | +0.06% | −0.20% | 6 / 12 / 28 |

**V11 is effectively equal to V10.** Both predict a Kaggle score of ≈ 0.00936 (train30 × 1.415). 28 of the 46 tests are bit-identical, and no climate moves by more than 0.06% on average.

## The two fixes

### 1. Cooling gain 0.85 → 0.82

This partly fixes the hot-climate comfort drift, but on 30 days the gain is small:

| Test | V10 → V11 | Comfort, V10 → V11 | V11 vs V9 |
|---|---:|---:|---:|
| `train_7/phoenix_3` | −0.39% | 0.00005 → 0.00004 | still +0.59% |
| `stress_3/phoenix_5` | −0.15% | 0.00008 → 0.00006 | |
| `train_8/phoenix_4` | −0.11% | 0.00008 → 0.00006 | |

The comfort penalty stays above V9's 0.00003 on all three. In exchange, these tests get worse:

| Test | V10 → V11 | Comfort, V10 → V11 |
|---|---:|---:|
| `train_5/phoenix_1` | +1.04% | 0.00006 → 0.00008 |
| `train_2/singapore_1` | +0.22% | 0.00001 → 0.00003 |

The 7-day check claimed a comfort of 0.00001 on the phoenix tests. That does not hold over 30 days.

### 2. Severe-gap 3.0 h guard (mean_gap ≥ 11.5 K)

This did not fix `train_7/minneapolis_1`. That test scores 0.03241 on V11 against 0.03240 on V10 and 0.03226 on V9, and its comfort penalty is still 0.00093 (V9 had 0.00069). So the cold arrival there is not caused by the lead time.

The guard also hurt `train_7/fairbanks_1`, the third-heaviest test, by +0.49%: its comfort penalty rose from 0.00206 to 0.00235. It helped `stress_2/denver_1` by −0.51% (comfort 0.00012 → 0.00003) and `train_4/fairbanks_4` by −0.95%.

## Suggestions

- The 7-day checks keep disagreeing with the 30-day ones (`phoenix_5` in V10, the phoenix comfort numbers in V11). Validate on 30 days, or at least on 14 days that span 2 weekends, before claiming a fix.
- For `train_7/minneapolis_1`, compare the V9 and V10 per-zone arrival temperatures at opening time. The +0.46% regression came in with V10 and survives the 3 h guard. The likely cause is the moderate-cold JIT ramp (upgrade 3), which is active when T_out ≥ 258 K: it starts only 1.5 h before opening for zones that are not in the deep-gap group.
- The V11 `submission.ipynb` is correct: it contains `submission.py` inline, byte-identical. It is 977 KB, which is under the 1 MB limit.
