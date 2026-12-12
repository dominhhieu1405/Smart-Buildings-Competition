# VietPlusV13 — Technical Datasheet (Uniting V8's Cooling Edge + V12's Cold/Mixed Gains)

## 1. Why V8 (0.00935) Beat V9 (0.00939) on Kaggle — and How V13 Captures Both
Cross-referencing the 46-test 30-day tables (`V8_vs_V5` and `V10_vs_V9_V5`):
- **V8 beat V9 on `train30` (`0.006624` vs `0.006633`)** because V8 had an intermediate cooling release tier (`cool = [[0.960, 2.0], [0.978, None]]`), winning big on `phoenix_8` (`-3.48%`), `fairbanks_6` (`-2.64%`), `phoenix_3` (`-2.16%`), `denver_2` (`-1.26%`), `denver_3` (`-1.17%`), `singapore_8` (`-1.13%`), and `atlanta_1` (`-0.75%`).
- **V8's weakness** was `whiten=True` + `0.960`, which caused false-flag comfort spikes on `singapore_6` (`+4.18%`, `comf 0.00028`) and `atlanta_7` (`+3.68%`, `comf 0.00010`).
- **V9's over-correction** reverted all the way to `cool = [[0.987, None]]`, throwing away V8's cooling gains.

## 2. VietPlusV13 Architecture (All Changes 30-Day Verified)
1. **Safe 2-Tier Unwhitened Cooling Ladder (`gate_all.json`, `cool = [[0.978, 2.0], [0.987, None]]`)**:
   - Captures cooling savings between `0.978 <= P < 0.987` (`+2.0 K`) without V8's whitened false flags:
     - `train_7/singapore_6` (30d): **`0.00520`** (`comf 0.00000`, vs V8 `0.00548`, V9 `0.00526`).
     - `train_7/phoenix_3` (30d): **`0.00507`** (`comf 0.00003`, vs V9 `0.00509`, V10 `0.00514`).
     - `hard/stress_5/atlanta_7` (30d): **`0.00135`** (`comf 0.00004`, vs V8 `0.00141`, V9 `0.00136`).
2. **Full `3.0 h` Deep-Gap Preheat + Moderate-Cold Heating JIT Ramp (`1.50 h -> 0.25 h` when `T_out >= 258 K`)**:
   - `hard/train_7/minneapolis_1` (30d): **`0.03220`** (vs V9 `0.03226`, V10 `0.03240`, V8 `0.03262`).
   - `train_4/denver_2` (30d): **`0.00474`** (vs V9 `0.00478`); `train_5/denver_3` (30d): **`0.00336`** (vs V9 `0.00341`).
3. **Band-Guarded Cooling Gain (`RESP_COOL = 0.84` for `295.5 K < T < 296.55 K`)**:
   - Preserves full cooling authority near `297.0 K` so comfort stays at V9's `0.00003`.

## 3. Packaging
- `submission.py` (867.2 KB, standalone CPU NumPy, bit-for-bit verified).
- `submission.ipynb` (inline code cell matching V5/V9/V11/V12 for direct Kaggle grading).
