# VietPlusV9: full 46-test, 30-day audit (independent rerun)

Same harness, machines and test split as the V8 audit (`--steps` = full 8640, 0 errors, 46/46 finished).
Per-test numbers: `V9_vs_V8_vs_V5_all46_30d.csv`.

## Summary

| group | n | V9 | V8 | V5 | V9 vs V8 | V9 vs V5 | wins vs V8 | wins vs V5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train30 | 30 | 0.006633 | **0.006624** | 0.006645 | +0.13% | −0.19% | 11/30 | 16/30 |
| hard16 | 16 | **0.011912** | 0.011935 | 0.012015 | −0.19% | −0.86% | 7/16 | 13/16 |
| unseen stress buildings | 6 | **0.006003** | 0.006027 | 0.006062 | −0.39% | −0.97% | 4/6 | 4/6 |
| hard, known buildings | 10 | **0.015457** | 0.015480 | 0.015587 | −0.15% | −0.83% | 3/10 | 9/10 |

Per-climate mean change vs V8: atlanta −0.26%, denver +0.44%, fairbanks +0.57%, minneapolis −0.22%,
phoenix +0.67%, singapore −0.54%.

## What the data says

1. **V9 behaves as designed: it is V5 everywhere except where the deep-gap ramp fires.**
   28/46 tests are within 0.2% of V5. The tests that move are all cold-night cases
   (fairbanks, minneapolis, denver), where V9 keeps the ramp gains:
   `stress_2/denver_1` −2.37%, `t2/fairbanks_2` −1.89%, `h/t7/minneapolis_1` −1.26%, `h/t7/fairbanks_1` −1.17%.
2. **V8's hot/humid regressions are gone**, as intended: `t7/singapore_6` −4.01% vs V8 (back to V5 level),
   `stress_5/atlanta_7` −3.55%, `t8/singapore_7` −0.77%, `t4/atlanta_5` −0.65%, `stress_4/singapore_5` −0.65%.
3. **But V9 also gives back V8's gains.** These came from the whitened gate/ladder, not from the ramp:
   - `t4/phoenix_8` +3.60% vs V8
   - `stress_6/fairbanks_6` +2.71% vs V8
   - `t7/phoenix_3` +2.21% vs V8
   - `t4/fairbanks_4` +1.94% vs V8
   - `t4/denver_2` +1.27% vs V8
   - `t5/denver_3` +1.19% vs V8
   - `t1/singapore_8` +1.15% vs V8

   Net effect: train30 is 0.13% worse than V8, hard16 is 0.19% better.
4. **Correction to EXPLAIN.md:** the doc credits the deep-gap ramp with −2.50% on unseen
   `stress_6/fairbanks_6`. In V9 (ramp kept, gate reverted) `stress_6/fairbanks_6` is 0.00227, the same as V5
   (+0.15%). So that −2.5% came from V8's whitened gate, not from the ramp. The ramp's verified wins are
   `stress_2/denver_1`, `t2/fairbanks_2`, `h/t7/fairbanks_1` and `h/t7/minneapolis_1`.

## Expected Kaggle

Using the observed LB/train30 ratio of about 1.41: V5 ≈ 0.00937, V8 ≈ 0.00934, V9 ≈ 0.00935.
The three versions differ by about 0.2% (≈ 0.00002), which is likely below leaderboard noise.
V9 is the safest of the three: it has no large per-test regression vs V5, and its worst case is
`t8/atlanta_1` at +0.42%.

## Suggested next experiment (if time allows)

The V8 gate helps on dry and cold sites (phoenix, fairbanks, denver) and hurts on humid ones (singapore, atlanta).
Worth testing on the full 46, not on the 7-day hot8 screen alone:
- **(a)** V8's whitened gate on the **heating side only**, with cooling = `[[0.987, None]]`.
- **(b)** The whitened gate with a single cooling rung (no +2 K step).

Isolating which half of the V8 gate produced the phoenix/fairbanks gains would show whether both sets of
gains can be kept together.
