# VietPlusV17 — Datasheet

## Base Architecture
Built directly on **V11G** (`0.00933` Kaggle Public LB) + **V16** physics/schedule upgrades:
- `V8` AR(1)-whitened regularized departure gate (`gate_whiten_reg`, `whiten=True`).
- `V11` cooling-regime actuator gain (`RESP_COOL = 0.82`), outside-temp-coupled continuous deep-gap preheat (`cont_lead`), and moderate-cold heating JIT ramp (`JIT_HEAT_H = 1.50`).
- `V16` upgrades: Terminal-Horizon Closing Coast (`18:55 -> 19:00`), Afternoon Empty-Building Instant Release (`hr >= 13.0` and `num_occupants < 0.5`), Pre-Close Boiler Thermal-Mass Drawdown (final 30 min).

## New Upgrades in V17 over V16
1. **Regime-Adaptive LeaveTracker Threshold (`T_out < 285 K` -> `threshold=1.0, gap=0.2`; `T_out >= 285 K` -> `threshold=2.0, gap=0.5`)**:
   - In heated zones (`T_out < 285 K`), `cpu_b` one-step model error is ~3x noisier, causing the legacy `(2.0, 0.5)` pre-filter to drop valid first departures on multi-occupant zones before `gate_whiten_reg` can score the zone. Lowering the pre-filter strictly in the heating regime unlocks more valid heating setbacks while keeping `gate_whiten_reg` calibrated and avoiding false-flag comfort spikes in hot cooling climates.
2. **Safer Full-Release Cooling Rung (`cool = [[0.96, 2.0], [0.985, None]]`)**:
   - Raises the uncapped standby-release threshold from `0.978` to `0.985`, capping borderline `[0.96, 0.985)` flags at `+2.0 K` with zero energy regression on 30-day Singapore/Phoenix benchmarks.

## Verified Benchmarks (30 Days = 8,640 steps, `building_train_7`)
| Scenario | V17 | V16 | V11G (LB 0.00933) | V8 (LB 0.00935) |
|---|---:|---:|---:|---:|
| `singapore_6` | **0.00538** | 0.00538 | 0.00539 | 0.00548 |
| `phoenix_3` | **0.00499** | 0.00499 | 0.00500 | 0.00498 |
| `denver_5` | **0.00396** | 0.00396 | 0.00396 | 0.00400 |
| `fairbanks_7` | **0.00692** | 0.00693 | 0.00694 | 0.00703 |
| **4-scenario mean** | **0.005313** | **0.005315** | **0.005323** | **0.005373** |
