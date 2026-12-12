# SmartHVACController (VietPlusV8) — Plain-Language Architecture & Mechanism Guide

This controller is a single-file, CPU NumPy-only physics-informed Model Predictive Control (MPC) policy for the **NeurIPS 2026 Smart Buildings Challenge** (Round 2 simulator). It uses no internet access, no scenario or building IDs, no billing exploits, and embeds all lightweight model weights in-memory (`827.8 KB`).

## 1. Benchmark Summary
- **Round 1 confirmed 30-day baseline (`VietPlusV5`, all 46 tests, unmodified `bench.py`)**:
  - `train30 = 0.00665` (`-8.43%` vs `cpu_b` `0.00726`)
  - `hard16 = 0.01202` (`-14.34%` vs `cpu_b` `0.01403` — meets target `<= 0.01214`)
- **Round 3 upgrade (`VietPlusV8`, verified in honest Leave-One-Building-Out mode across 12 representative scenarios, 7-day)**:
  - `probe6 train(5)`: `0.01373 -> 0.01360` (**`-0.95%`**), including `phoenix_5` `0.01224 -> 0.01192` (**`-2.61%`**, `comfort = 0.00000`).
  - `probe6 hard(1)` (`hard/building_train_7/fairbanks_1`): `0.05337 -> 0.05285` (**`-0.97%`**).
  - `rest6` cold hard scenarios: `hard/building_stress_2/denver_1` `0.01017 -> 0.00997` (**`-1.97%`**), `hard/building_train_1/minneapolis_1` `0.01320 -> 0.01314` (**`-0.45%`**).
  - Zero regressions across all 12 scenarios.

## 2. Three-Layer Architecture (Bottom to Top)

### Layer A — Geometry-Prior Thermal Model & Guarded Residual MLP (`cpu_b`, Daniel Wu, Apache-2.0)
- **Physical zone model**: Estimates each zone's thermal capacitance, exterior envelope conductance, and VAV airflow response from building metadata geometry.
- **Online disturbance observer**: Tracks an exponential moving average (`residual`) of unmodeled heat gains/losses (sunlight, occupancy, inter-zone conduction) per zone, and compensates for the simulator's 1-step observation delay.
- **Guarded 2-member MLP drift ensemble**: Two compact NumPy MLPs (`member_0.npz`, `member_1.npz`, embedded in-memory) predict residual free-drift corrections, applied only when inputs are in-distribution and both models agree (`disagreement_limit = 0.15`, `correction_limit = 0.25`, `alpha = 0.75`).
- **Closed-form AHU/VAV optimization**: For each Air Handling Unit (AHU), enumerates supply-air temperature targets and economizer recirculation levels, inverts the zone thermal model to find the minimum static pressure, VAV damper openings, and reheat valve positions that keep every zone in-band, and turns the AHU **completely off** (`run = 0`) whenever free-floating keeps zones inside the band.

### Layer B — Fine Grid, Airflow Return Mixing, Demand Hot Water, Holiday & Whitened Occupancy Gate (`Viet1004`, Apache-2.0 + Round 3 Upgrade)
- **Fine supply-air & economizer grid**: Searches 0.5 K supply-air steps (285–305 K) plus extra recirculation fractions `(0.0, 0.2, 0.4, 0.55)` when outside air is cooler than return air, capturing free cooling with minimal fan power.
- **Airflow-weighted return air mixing (`return_air = "flow"`)**: Matches the Round 2 simulator's physical return-air mixing by weighting each zone's temperature by its VAV airflow.
- **Demand-based hot-water reset (`_cool_water`)**: Lowers the boiler tank setpoint to the coolest temperature that still delivers current reheat demand with ~39% valve headroom (`water_headroom = 0.612`, `water_margin = 3.29 K`), cutting tank standing loss without starving coils.
- **Weekday holiday detector**: On weekdays when `num_occupants` stays 0 past morning opening, releases the entire building to the standby band so empty holidays burn zero HVAC energy.
- **AR(1)-whitened departure tracker + regularized confidence gate (`whiten=True`, `gate_whiten_reg`)**:
  - Each occupant contributes ~70 W of internal heat. When total building headcount drops in the afternoon, the zone that lost a person shows a negative step in the MPC's one-step prediction error.
  - Enabling AR(1) whitening (`whiten=True`) removes slow thermal drift autocorrelation from the prediction error so true departure steps stand out sharply against solar/envelope drift.
  - A regularized NumPy boosted-tree classifier (`gate_all.json`, trained on 3,416 whitened departure events across all 6 training buildings and LOBO-validated at **99.1%+ precision** in cooling) outputs `P(zone vacant)`:
    - **Cooling 2-step ladder**: `P >= 0.960` relaxes upper bound by `+2.0 K`; `P >= 0.978` releases cooling fully to `standby_maximum`.
    - **Heating conservative release**: `P >= 0.93` relaxes lower bound by `-1.0 K`.

### Layer C — Deep-Cold & Supervisory Enhancements (building on `CtrlX` by Semyon Morev, Apache-2.0, and `penalty_audit` by Ahmad Dweikat, MIT)
1. **Full night & weekend setback release (`standby_minimum = 240 K`, `standby_maximum = 322 K`)**:
   - Eliminates overnight frost-floor ventilation loops that otherwise pull 30% freezing outside air through an empty building all night and on weekends.
2. **Widened cold-side free-drift clip (`-5.0 -> -8.0 K/step`)**:
   - Prevents the one-step MPC from under-requesting reheat on large exterior zones during extreme Arctic cold (`-35 °C`).
3. **Afternoon empty-building release (`>= 13:00`, 2 consecutive zero-occupant steps)**:
   - Immediately releases the entire building to standby once everyone has left for the day.
4. **Smooth per-zone deep-gap preheat ramp (`03:00–05:24`)**:
   - At 3 hours before opening (`03:00`), each AHU group's observed overnight cooling gap (`comfort_lo - T_zone`) is checked.
   - Only groups with an extreme overnight drop (`mean_gap >= 8.5 K` or `max_gap >= 15.0 K`) latch an early preheat ramp.
   - Instead of jumping immediately to `eco_band[0]` at 03:00, each zone ramps linearly from `lo_start = min(0.40 * T_0300 + 0.60 * eco_lo, eco_lo)` up to `comfort_lo + margin` at `05:24` (`remaining <= 0.60 h`) with `recovery = 1.25` steps. This avoids an early-morning boiler spike while still delivering full morning comfort on leaky buildings in extreme cold.

## 3. Open-Source Attribution
- **Daniel Wu (`cpu_b`)**: `TransferPolicy`, `ResidualEnsemble`, `ResidualPolicy`, and `member_0.npz` / `member_1.npz` (Apache-2.0).
- **Viet1004 (`Read Between the Lines`)**: `ScoreRates`, `ObjectiveMPC`, `LeadBandMPC`, `NightChooserMPC`, `FineGridMPC`, `HolidayMPC`, `LeaveTracker`, `DetectorMPC`, `ColdOccMPC`, `occ_gate`, `GatedOccMPC`, `TunedGatedMPC`, and tuned MPC parameters (Apache-2.0).
- **Semyon Morev (`CtrlX`)**: Cold-side free-drift clip (`-8 K/step`) and night-release physics analysis (Apache-2.0).
- **Ahmad Dweikat (`penalty_audit`)**: Round 2 floor-240 / ceiling-322 setback audit (MIT).
