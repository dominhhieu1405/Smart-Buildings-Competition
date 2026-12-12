# VietPlusV13 — 46-test, 30-day feedback

All 46 tests ran for 30 days (8640 steps) with 0 errors. The per-test numbers are in `V13_vs_V10_V8_V11_V9_all46_30d.csv`.

## Real Kaggle scores so far (from the user)

| Version | LB | train30 (local) | LB / train30 |
|---|---:|---:|---:|
| **V8** | **0.00935** | 0.006624 | **1.4115** |
| V10 | 0.00937 | 0.006612 | 1.4171 |
| V11 | 0.00937 | 0.006613 | 1.4169 |
| V9 | 0.00939 | 0.006633 | 1.4157 |
| V5 | 0.00940 | 0.006645 | 1.4145 |
| HBD (public notebook) | 0.00946 | 0.006657 | 1.4211 |

- Across these six versions, train30 is the best local predictor of the LB (r = 0.86).
- The hard16 and cold-heavy groups rank versions almost opposite to the LB. HBD is the best of them on hard16 but the worst on the LB. **Do not tune for extreme cold**: the hidden set (6 unseen buildings × 5 unseen weather stations) is not dominated by it.
- V8 beats its own train30 prediction by about 0.2%. The only behavioural difference between V8 and V9 is V8's **AR(1)-whitened gate with the cooling ladder `[[0.960, 2.0], [0.978, None]]`**. Its afternoon release is dead code, shown bit-identical in an ablation. Locally that gate was worth only −0.13% on train30, and it caused comfort spikes on `singapore_6` and `atlanta_7`. On the hidden set it was worth −0.4% against V9.
- The V10 upgrades also carried over to the LB: V9 0.00939 → V10 0.00937.

## V13 results

| Group | V13 | V10 | V11 | V8 | V9 | V13 vs V10 | V13 vs V8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train30 | 0.006616 | **0.006612** | 0.006613 | 0.006624 | 0.006633 | +0.07% (8 W / 17 L) | −0.12% |
| hard16 | **0.011887** | **0.011887** | 0.011899 | 0.011935 | 0.011912 | +0.00% | −0.40% |
| unseen stress 6 | 0.005985 | 0.005982 | **0.005968** | 0.006027 | 0.006003 | +0.06% | −0.69% |
| all 46 | 0.008450 | **0.008447** | 0.008452 | 0.008471 | 0.008469 | +0.03% (12 W / 25 L) | −0.26% |

**Locally, V13 is equal to V10 and V11.** Its train30 prediction is ≈ 0.00936, which is what V10 and V11 predicted, and they actually scored 0.00937.

### What worked
- The band-guarded cooling gain fixed the phoenix comfort drift. The comfort term is back to V9's level, 0.00003:
  - `phoenix_4`: −0.43% vs V10
  - `stress_3/phoenix_5`: −0.45% vs V10
  - `phoenix_3`: −1.36% vs V10
  - `phoenix_8`: −1.75% vs V10
- The always-3.0 h deep lead finally fixed `train_7/minneapolis_1`: 0.03223, against 0.03240 for V10 and 0.03226 for V9. Its comfort term dropped from 0.00093 to 0.00064.

### What hurt
The unwhitened 0.978 rung adds comfort penalty on mild and humid tests, so the cooling ladder gives back what the phoenix fixes gain:

| Test | Change vs V10 | Comfort, V10 → V13 |
|---|---:|---:|
| `singapore_8` | +0.49% | 0.00008 → 0.00012 |
| `train_1/phoenix_5` | +0.43% | 0.00013 → 0.00019 |
| `atlanta_3` | +0.74% | 0.00001 → 0.00004 |
| `stress_5/atlanta_7` | +0.75% | 0.00003 → 0.00004 |
| `fairbanks_5` | +0.76% | 0.00001 → 0.00002 |
| `fairbanks_8` | +0.44% | 0.00005 → 0.00005 (no change) |

By climate, V13 vs V10:

| Climate | Change |
|---|---:|
| atlanta | +0.29% |
| singapore | +0.13% |
| phoenix | −0.53% |
| fairbanks | −0.05% |

## Suggested next experiment

Since the LB rewarded V8's gate specifically, test **V8's exact gate inside V13**: the whitened gate weights, `"whiten": true`, and cool `[[0.960, 2.0], [0.978, None]]`. Keep all of V13's other changes: the guarded cooling gain, the always-3 h deep lead and the JIT ramp. This tests whether the hidden-set gain from the gate stacks on top of the V10 gains, which would put the expected LB near 0.00933.

The local 46-test suite cannot resolve differences this small. Use it only to rule out regressions larger than about 0.3% on train30.
