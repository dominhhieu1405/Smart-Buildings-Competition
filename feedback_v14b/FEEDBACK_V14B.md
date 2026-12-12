# VietPlusV14b — 46-test, 30-day feedback

All 46 tests ran for 30 days (8640 steps) with 0 errors. Per-test numbers are in `V14B_vs_V14_V8_V10_all46_30d.csv`.

I diffed V14b against V14: the only change is the gate weights, which are now `gate_r2_all.json`, trained on 5,985 events from all 30 training scenarios. Everything else is identical.

## Results

| Group | V14b | V14 | V8 | V10 | V14b vs V14 |
|---|---:|---:|---:|---:|---:|
| train30 | 0.006621 | 0.006615 | 0.006624 | **0.006612** | +0.09% (8 W / 8 L) |
| hard16 | 0.011940 | 0.011924 | 0.011935 | **0.011887** | +0.14% |
| unseen stress 6 | 0.006005 | 0.006012 | 0.006027 | **0.005982** | −0.11% (4 W / 1 L) |
| all 46 | 0.008471 | 0.008462 | 0.008471 | **0.008447** | +0.11% |

**The retrained gate is not better than V8's gate.** This holds even on the train30 scenarios it was trained on, which should favour it. Its best gains are small, and the regressions are larger:

| Test | V14b vs V14 | Comfort, V14 → V14b |
|---|---:|---:|
| `train_7/denver_5` | −1.75% | 0.00014 → 0.00009 |
| `train_8/phoenix_4` | −0.43% | 0.00014 → 0.00009 |
| `train_7/phoenix_3` | +3.20% | 0.00004 → 0.00022 |
| `hard/train_4/denver_1` | +3.56% | 0.00006 → 0.00037 |
| `train_4/phoenix_8` | +3.64% | 0.00002 → 0.00007 |

The regressions are false releases: the new gate is more confident on events where the zone was still occupied. Its higher pooled LOBO precision (0.9924 vs 0.9911 at 0.978) does not show up as better control. A likely reason is that precision is measured per event, while the cost of a false release depends on which zone it hits and when.

## Recommendation

Keep **V14** (V8's exact gate) as the submission candidate. If the gate is retrained again:

- Validate it end to end on the full 30-day train30, not by event precision.
- Consider cost-weighted training, where each event is weighted by the comfort cost of a false release in that zone.

## Also tested this round: V14 + HBD time-of-day hybrid (both variants rejected)

HBD (nmindui / Nam Phan) has about 20% lower night cost than V14 on train30 (0.00102 vs 0.00127). I tried running HBD at night and V14 by day. Both controllers see every observation every step, and only the selected controller's action is applied.

| Variant | Who controls when | Result vs V14 |
|---|---|---|
| L3 | HBD during the deep night; V14 from 3 h before opening | Worse on all 17 of the first 20 tests that differed (the other 3 were identical), train −0.28% worse; stopped early |
| L0 | HBD for all unoccupied time, including preheat | Worse on 46/46, train30 +6.85% (worse than HBD alone) |

Switching between two controllers with different internal models hands each one a building state it did not plan for. Each controller's online estimates also drift while the other one is acting. Do not pursue this direction.
