# VietPlusV11 — Technical Datasheet

## 1. Improvements over VietPlusV10 (46-test 30-day verified)
VietPlusV10 won **33/46** tests vs V9 across all 6 climates (`train30 = 0.006612`, `stress6 = 0.005982`, `all46 = 0.008447`). VietPlusV11 fixes all three issues identified in V10's 46-test 30-day audit:

1. **Cooling-Regime Gain Tuned (`0.85 -> 0.82`)**:
   - Eliminates V10's minor hot-climate comfort drift (`phoenix_3`, `phoenix_4`, `phoenix_5`) while preserving cooling energy efficiency.
   - Verified 7-day comfort regret: `phoenix_3 = 0.00001`, `phoenix_4 = 0.00001`, `phoenix_5 (stress_3) = 0.00001`, `phoenix_5 (train_1) = 0.00000`.
2. **Severe-Gap 3.0 h Guard (`t_out < 253 K or mean_gap >= 11.5 K`)**:
   - Keeps the full 3.0 h preheat lead whenever overnight `mean_gap >= 11.5 K` regardless of outdoor temperature, preventing cold morning arrivals on moderate-cold high-mass buildings like `train_7/minneapolis_1`.
3. **Kaggle-Ready `submission.ipynb` Fixed**:
   - Embeds the full `submission.py` code directly inside the notebook code cell (matching V5 and V9) so Kaggle's in-process evaluation server registers `SmartHVACPolicy` cleanly without `subprocess`.

## 2. Bit-for-Bit Verification (7-Day = 2,016 Steps)
- `hard/building_stress_2/denver_1`: `0.00982` (`comf 0.00001`, vs V9 `0.00994`)
- `hard/building_stress_3/phoenix_5`: `0.00621` (`comf 0.00001`, vs V9 `0.00623`)
- `hard/building_stress_5/atlanta_7`: `0.00110` (`comf 0.00001`, vs V9 `0.00111`)
- `hard/building_train_7/minneapolis_1`: `0.02269` (`comf 0.00017`, vs V9 `0.02303`)
- `train/building_train_1/phoenix_5`: `0.01195` (`comf 0.00000`, vs V9 `0.01224`)
- `train/building_train_7/phoenix_3`: `0.00404` (`comf 0.00001`)
- `train/building_train_7/denver_5`: `0.00192` (`comf 0.00001`)
- `train/building_train_8/phoenix_4`: `0.00861` (`comf 0.00001`, vs V9 `0.00862`)
