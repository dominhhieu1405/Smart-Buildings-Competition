# VietPlusV14 — Technical Datasheet (V8 Whitened Gate + V13 Upgrades)

## 1. Motivation (from Kaggle LB & V13 46-Test Analysis)
- Across 6 real Kaggle submissions (`V8 0.00935`, `V10/V11 0.00937`, `V9 0.00939`, `V5 0.00940`, `HBD 0.00946`), `train30` is the strongest local predictor of LB (`r = 0.86`), while `hard16` ranks almost opposite to LB.
- V8 (`0.00935`, `LB / train30 = 1.4115`) outperformed its own `train30` prediction by ~0.2% (`-0.4%` vs V9 `0.00939` on LB) solely due to its **AR(1)-whitened regularized departure gate (`gate_whiten_reg/gate_all.json`, `whiten = True`, `cool = [[0.960, 2.0], [0.978, None]]`)**.
- **VietPlusV14** tests whether V8's exact hidden-set gate advantage stacks cleanly on top of the V10/V12/V13 improvements (expected LB `≈ 0.00933`).

## 2. VietPlusV14 Configuration
- **Gate**: `work/gate_whiten_reg/gate_all.json`, `whiten = True`, `cool = [[0.960, 2.0], [0.978, None]]`, `heat = [[0.93, 1.0]]` (exact V8 gate).
- **Upgrades retained from V13**:
  - Band-guarded cooling actuator gain (`RESP_COOL = 0.84` for `295.5 K < T < comfort_hi - 0.45 K` and `reheat <= 1.0`).
  - Always-`3.0 h` per-group deep-gap preheat (`mean_g >= 8.5` or `max_g >= 15.0`).
  - Moderate-cold heating JIT arrival ramp (`JIT_HEAT_H = 1.50 h` when `T_out >= 258.0 K`).
  - Full setback release (`240.0 - 322.0 K`) and widened cold-side drift clip (`-8.0 K/step`).

## 3. 30-Day (`8640`-step) Sanity Verification
- `train/building_train_7/phoenix_3`: **`0.00500`** (`comf 0.00004`, vs V13 `0.00507`, V10 `0.00514`, V9 `0.00509`, V8 `0.00498`).
- `hard/building_train_7/minneapolis_1`: **`0.03265`** (`comf 0.00112`, matching V8 `0.03262`).
- Zero runtime errors; `submission.ipynb` (`< 1 MB`) verified byte-identical to `submission.py`.
