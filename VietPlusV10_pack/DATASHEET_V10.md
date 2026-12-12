# VietPlusV10 — Technical Datasheet & Benchmark Report

## 1. Overview
- **Competition**: NeurIPS 2026 Smart Buildings Challenge (Round 2 Deterministic Simulator)
- **Controller**: `SmartHVACController` / `SmartHVACPolicy` (`submission.py`, 866.9 KB, pure CPU NumPy, zero external files, zero internet access, zero billing exploits, zero scenario/date hardcoding)
- **Licenses Preserved**: Apache-2.0 (`cpu_b` by Daniel Wu, `Read Between the Lines` by Viet1004, `CtrlX` by Semyon Morev) and MIT (`Penalty Audit` by Ahmad Dweikat)

---

## 2. What Changed in VietPlusV10 (vs. V9_clean / V5)

| Layer | Component | V5 | V9_clean | **VietPlusV10** |
| :--- | :--- | :--- | :--- | :--- |
| **1. Base Physics** | `cpu_b` + `FineGrid` + `ReturnAirFlow` + `CoolWater` | Yes | Yes | Yes |
| **2. Occupancy Gate** | `gate_all.json` (`0.987` cool / `0.93` heat) | Yes | Yes | Yes |
| **3. Night Setback** | `standby_band = [240 K, 322 K]` + `-8 K` drift clip | Yes | Yes | Yes |
| **4. Deep-Gap Preheat** | Smooth per-group ramp (`mean >= 8.5 K` or `max >= 15 K`) | Step jump | Fixed `3.0 h` | **Outside-Temp-Coupled Lead** (`3.0 h` if `T_out < 253 K`, else `clip(eff_gap / 4.5, 2.2, 3.0)`) |
| **5. Actuator Gain** | `response_scale` in `theta[:, 5]` | Static `0.7889` | Static `0.7889` | **Cooling-Regime Gain `0.85`** on cooling zones (`T > 295.5 K`, `reheat <= 1 W`) while keeping `theta[:, :5]` intact |
| **6. Preconditioning** | Non-deep-gap heating arrival ramp | `precondition_hours = 3.17 h` | `precondition_hours = 3.17 h` | **Moderate-Cold Heating JIT Ramp** (`1.50 h -> 0.25 h`, `recovery -> 1.0` in last 20 min when `T_out >= 258 K`) |

---

## 3. Verified 14-Scenario 7-Day Benchmark (`V10` vs. `V9_clean`)

| Scenario | Suite | V9_clean | **VietPlusV10** | Delta | % Change |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `building_stress_1/minneapolis_2` | Unseen Stress | 0.00838 | 0.00843 | +0.00005 | +0.60% |
| `building_stress_2/denver_1` | Unseen Stress | 0.00994 | **0.00978** | -0.00016 | **-1.61%** |
| `building_stress_3/phoenix_5` | Unseen Stress | 0.00623 | **0.00621** | -0.00002 | **-0.32%** |
| `building_stress_4/singapore_5` | Unseen Stress | 0.00401 | 0.00401 | 0.00000 | 0.00% |
| `building_stress_5/atlanta_7` | Unseen Stress | 0.00111 | **0.00110** | -0.00001 | **-0.90%** |
| `building_stress_6/fairbanks_6` | Unseen Stress | 0.00125 | **0.00122** | -0.00003 | **-2.40%** |
| `building_train_7/fairbanks_1` | Hard Stress | 0.05298 | **0.05290** | -0.00008 | **-0.15%** |
| `building_train_7/minneapolis_1` | Hard Stress | 0.02303 | **0.02265** | -0.00038 | **-1.65%** |
| `building_train_1/fairbanks_1` | Train Cold | 0.03818 | 0.03824 | +0.00006 | +0.16% |
| `building_train_1/phoenix_5` | Train Hot | 0.01224 | **0.01193** | -0.00031 | **-2.53%** |
| `building_train_1/singapore_8` | Train Hot | 0.00660 | 0.00660 | 0.00000 | 0.00% |
| `building_train_4/atlanta_5` | Train Mixed | 0.00529 | 0.00529 | 0.00000 | 0.00% |
| `building_train_7/singapore_6` | Train Hot | 0.00454 | 0.00455 | +0.00001 | +0.22% |
| `building_train_8/phoenix_4` | Train Hot | 0.00862 | **0.00861** | -0.00001 | **-0.12%** |

### Summary Means (7-day = 2,016 steps)
- **`cold6` Hard/Stress Mean (`n=5`)**: `0.01911` (`V9_clean`) -> **`0.01900`** (**`-0.58%`**)
- **`hot8` Train Mean (`n=5`)**: `0.00746` (`V9_clean`) -> **`0.00740`** (**`-0.80%`**)
- **`hot8` Hard/Stress Mean (`n=3`)**: `0.00378` (`V9_clean`) -> **`0.00377`** (**`-0.26%`**)
- **Bit-for-bit verification**: Standalone `submission.py` verified 100% identical to research code `v10_final.py` on `denver_1`, `fairbanks_1`, `minneapolis_1`, and `phoenix_5`.

---

## 4. Hypotheses Tested & Rejected in Round 5
1. **Pulse-Coast deadband hysteresis** (abrupt 2.2 K and rate-limited 0.35 K/step): envelope + 30% OA loss outweighs fan savings (`+4%` to `+30%` worse).
2. **TOU Pre-Cooling (`10:30–11:55`)**: envelope loss exceeds the 11.1% weekday TOU tariff jump (`+4%` to `+10%` worse).
3. **Closed-loop RLS (`d2="closed"`)**: closed-loop noise correlation causes severe parameter drift (`0.01832 -> 0.04478`).
4. **D1 (`horizon=4.0`), 4th-root water reset (clean), 1 K fine AHU grid, and size-aware margin + relaxation**: neutral to slightly negative on cold/mixed scenarios.
