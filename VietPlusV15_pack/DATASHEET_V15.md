# VietPlusV15
- Base: VietPlusV8 exact core (`gate_whiten_reg/gate_all.json`, `whiten=True`, `cool=[[0.960, 2.0], [0.978, None]]`, `heat=[[0.93, 1.0]]`, `EVENING_RELEASE_HOUR=13.0`, `DEEP_WINDOW_H=3.0`).
- Removed both V12 regressions:
  - Dropped (a) forced 3.0 h deep-gap lead (`if True:`).
  - Dropped (b) `RESP_COOL = 0.84` + `COOL_GUARD_K = 0.45`.
- Kept clean V10/V11 upgrade: `JIT_HEAT_H = 1.50` (`T_out >= 258 K`, non-deep-gap zones).
