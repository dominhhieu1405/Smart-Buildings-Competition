# VietPlusV14b — Technical Datasheet

## Difference vs VietPlusV14
- **Identical controller & hyperparameters to VietPlusV14** (`whiten = True`, `cool = [[0.960, 2.0], [0.978, None]]`, `heat = [[0.93, 1.0]]`, `RESP_COOL = 0.84` guarded, `3.0 h` deep-gap, `1.50 h` JIT heat, `240–322 K` standby, `-8.0 K` drift clip).
- **Upgraded Gate (`gate_r2_all.json`)**: Trained with `HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=300, min_samples_leaf=60, l2_regularization=10.0)` on **5,985 AR(1)-whitened departure events across all 30 Round-2 training scenarios** (vs 3,416 events across 12 scenarios in V8/V14).
- **LOBO Validation Across All 6 Buildings**:
  - `@0.960`: `75.8%` recall, **`0.9899` precision** (vs V8 `75.3% / 0.9878`).
  - `@0.978`: `68.1%` recall, **`0.9924` precision** (vs V8 `67.3% / 0.9911`).
  - `@0.987`: `55.9%` recall, **`0.9958` precision** (vs V8 `55.3% / 0.9931`).
