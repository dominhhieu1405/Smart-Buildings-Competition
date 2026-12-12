# VietPlusV15 — 46-test, 30-day feedback

All 46 tests ran for 30 days with 0 errors. Per-test results are in `V15_vs_V11G_V8_V14_all46_30d.csv`.

**What V15 is.** I diffed the code. V15 is V8 exactly, plus one change: the moderate-cold JIT heating ramp (V10 upgrade 3). It drops V10 upgrades 1 and 2:
- the cooling gain 0.82 / 0.85;
- the outside-temperature-coupled deep-gap lead, so V15 keeps V8's fixed 3 h ramp.

The gate is byte-identical to V8's.

## Results

| Group | V15 | **V11G** | V8 | V14 | V15 vs V11G | V15 vs V8 |
|---|---:|---:|---:|---:|---:|---:|
| train30 | 0.006613 | **0.006603** | 0.006624 | 0.006615 | +0.15% (4 W / 16 L) | −0.17% (16 W / 0 L) |
| hard16 | 0.011926 | **0.011868** | 0.011935 | 0.011924 | +0.49% (1 W / 14 L) | −0.07% |
| unseen stress 6 | 0.006015 | **0.005987** | 0.006027 | 0.006012 | +0.47% | −0.19% |
| all 46 | 0.008461 | **0.008435** | 0.008471 | 0.008462 | +0.31% (5 W / 30 L) | −0.12% |

The JIT ramp on its own is a clean gain over V8: 16 train wins and 0 losses. Overall, though, V15 is level with V14 and **worse than V11G** (V11 + V8 gate) on 30 of 46 tests.

## What V11G's extra two upgrades are worth

Comparing V11G with V15 isolates V10 upgrades 1 and 2 on top of the V8 gate.

**Upgrade 2 (outside-temperature-coupled deep lead)** is the bigger gain, mostly on cold and mixed tests:

| Test | V11G vs V15 |
|---|---:|
| `minneapolis_1` (train_7) | −1.3% (comfort 0.00108 → 0.00071) |
| `stress_2/denver_1` | −1.0% |
| `atlanta_1` | −0.8% |
| `denver_5` | −0.8% |

By climate, V11G vs V15: atlanta −0.41%, denver −0.39%, minneapolis −0.49%.

**Upgrade 1 (cooling gain 0.82)** costs on hot tests:

| Test | V11G vs V15 | Comfort, V15 → V11G |
|---|---:|---:|
| `phoenix_8` | +3.5% | 0.00002 → 0.00007 |
| `phoenix_1` | +1.0% | |

By climate, phoenix as a whole is +0.71% for V11G vs V15.

## Recommendation and possible next variant

Submit **V11G**. It is the best on all four groups except unseen-6, where it ties.

If you try one more variant, test **V11G with the cooling gain removed** (keep `theta[:,5]` at `response_scale`, i.e. no `RESP_COOL`). The expected effect:
- recover the phoenix losses listed above;
- keep the deep-lead and JIT gains.

Make sure every hot test (phoenix, singapore) is checked over the full 30 days.
