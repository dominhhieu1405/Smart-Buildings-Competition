# VietPlusV9 — Architecture & Changes

## Summary
`VietPlusV9` is a single-file, CPU NumPy-only, self-contained Kaggle submission for the NeurIPS 2026 Smart Buildings Challenge. All weights (`member_0.npz`, `member_1.npz`, `gate_all.json`) are zlib+base64 embedded in-memory.

## What Changed from V8 -> V9 (Grounded in Full 46-Test 30-Day Audit)
1. **Reverted AR(1)-whitened gate + aggressive `0.960/0.978` cooling ladder -> Calibrated `gate_all.json` (`whiten=False`, `cool=[[0.987, None]]`, `heat=[[0.93, 1.0]]`)**:
   - Eliminates 100% of V8's comfort regressions on humid/hot & unseen stress buildings (`t7/singapore_6 +4.15%`, `stress_5/atlanta_7 +2.81%`, `stress_4/singapore_5 +0.63%`, `stress_3/phoenix_5 +0.47%`, `t8/singapore_7 +0.74%`, `t4/atlanta_5 +0.58%`, `t8/phoenix_4 +0.57%`) as well as V8's cold-building whitened-gate comfort spikes (`h/t7/minneapolis_1`, `h/t7/fairbanks_1`, `t7/fairbanks_7`).
2. **Kept 100% of V8's Smooth Per-Zone Deep-Gap Preheat Ramp (`03:00–05:24`)**:
   - Latches per AHU group at `remaining <= 3.0 h` only when `mean(gap) >= 8.5 K` or `max(gap) >= 15.0 K`.
   - Ramps smoothly from `min(0.40 * T_0300 + 0.60 * eco_lo, eco_lo)` to `comfort_lo + margin` by `05:24` (`remaining <= 0.60 h`) with `DEEP_RECOVERY = 1.25`.
   - Proven driver of `-2.50%` on unseen `stress_6/fairbanks_6`, `-1.74%` on unseen `stress_2/denver_1`, `-1.13%` on `h/t7/fairbanks_1`, and `-2.18%` on `t2/fairbanks_2`.
3. **Removed Dead Afternoon Empty-Building Release Code (`>=13:00`)**:
   - Verified 0.0% impact (bit-identical across all 6 tested scenarios in 30-day ablation).
4. **Retained Proven Core**:
   - Full night/weekend setback (`240 K – 322 K`), `-8.0 K` cold-side free-drift clip, `cpu_b` residual ensemble, `Viet1004` fine supply-air grid, flow-weighted return air, demand-based hot water, holiday detector.

## Third-Party Notices
- `cpu_b` (`TransferPolicy`, `ResidualPolicy`): Daniel Wu, Apache-2.0.
- `Viet1004` (`ObjectiveMPC`, `FineGridMPC`, `HolidayMPC`, `DetectorMPC`, `GatedOccMPC`, `TunedGatedMPC`): Viet1004, Apache-2.0.
- `CtrlX` (`-8 K` drift clip & `240 K` floor analysis): Semyon Morev, Apache-2.0; `240–322 K` audit: Ahmad Dweikat, MIT.
