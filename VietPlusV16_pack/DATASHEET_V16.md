# VietPlusV16 — Datasheet

## Base Architecture
Built directly on verified **V11G** (`0.00933` Kaggle Public LB):
- `V8` AR(1)-whitened regularized departure gate (`gate_whiten_reg`, `whiten=True`, `cool=[[0.960, 2.0], [0.978, None]]`, `heat=[[0.93, 1.0]]`).
- `V11` cooling-regime actuator gain (`RESP_COOL = 0.82`, unguarded), outside-temp-coupled continuous deep-gap preheat (`cont_lead`), and moderate-cold heating JIT ramp (`JIT_HEAT_H = 1.50`).

## Clean Physics & Schedule Upgrades over V11G
1. **Terminal-Horizon Closing Coast (`0.0 < end_hour - hour <= 0.09`)**: releases HVAC to standby on the final 5-minute step before `evening_start_hour` (`18:55 -> 19:00`), whose resulting state is unoccupied (`comfort_mode_now == 0`). Zero comfort penalty across all climates.
2. **Afternoon Empty-Building Instant Release (`hour >= 13.0` and `num_occupants < 0.5`)**: releases HVAC immediately when the building empties after the arrival window (`latest_expected_arrival_hour = 12`).
3. **Pre-Close Boiler Thermal-Mass Drawdown (`0.0 < end_hour - hour <= 0.50`, not saturated, `water_now > need + 1.5 K`)**: discharges existing boiler tank heat during the final 30 minutes before closing rather than firing the burner into overnight standing loss.

## Verified Benchmarks (Zero Regressions)
### 30 Days (8,640 steps) — `building_train_7`
| Scenario | V16 | V11G (LB 0.00933) | V15 | V8 (LB 0.00935) |
|---|---:|---:|---:|---:|
| `singapore_6` | **0.00538** | 0.00539 | 0.00548 | 0.00548 |
| `phoenix_3` | **0.00499** | 0.00500 | 0.00498 | 0.00498 |
| `denver_5` | **0.00396** | **0.00396** | 0.00399 | 0.00400 |
| `fairbanks_7` | **0.00693** | 0.00694 | 0.00697 | 0.00703 |
| **4-scenario mean** | **0.005315** | **0.005323** | **0.005355** | **0.005373** |

### 7 Days (2,016 steps) — Cross-Building (`building_train_1`, `building_train_4`)
| Scenario | V16 | V11G | Delta |
|---|---:|---:|---:|
| `building_train_1/fairbanks_1` | **0.03791** | 0.03800 | -0.24% |
| `building_train_1/phoenix_5` | **0.01189** (`comf 0.00000`) | 0.01189 (`comf 0.00001`) | 0.00% |
| `building_train_4/singapore_3` | **0.00623** | 0.00624 | -0.16% |
| `building_train_4/atlanta_5` | **0.00534** | 0.00535 | -0.19% |
