# VietPlusV14 — 46-test, 30-day feedback

All 46 tests ran for 30 days (8640 steps) with 0 errors. The per-test results are in `V14_vs_V13_V8_V10_all46_30d.csv`.

Before running, I checked that V14 is exactly V13 with V8's gate. The gate weight blob matches V8 byte for byte (md5), and the settings are `whiten: true` and cool `[[0.96, 2.0], [0.978, None]]`. Nothing else differs.

## Results

| Group | V14 | V13 | V10 | V8 | V14 vs V13 | V14 vs V8 |
|---|---:|---:|---:|---:|---:|---:|
| train30 | 0.006615 | 0.006616 | **0.006612** | 0.006624 | −0.02% (19 W / 7 L) | −0.13% (15 W / 2 L) |
| hard16 | 0.011924 | **0.011887** | **0.011887** | 0.011935 | +0.31% | −0.09% |
| unseen stress 6 | 0.006012 | 0.005985 | **0.005982** | 0.006027 | +0.45% | −0.25% |
| all 46 | 0.008462 | 0.008450 | **0.008447** | 0.008471 | +0.14% | −0.11% |

**The V13 upgrades stack on V8's gate locally.** V14 beats V8 on 15 of 30 train tests and loses only 2. It also keeps V13's train30 level.

## Expected LB

V8's gate made the hidden set score better than train30 predicts. V8's LB/train30 ratio was 1.4115, against 1.4157–1.4171 for V9, V10 and V11.

| Assumption about V14's ratio | Expected LB |
|---|---:|
| Same as V8 (1.4115) | **≈ 0.00934** |
| Same as V10 or V11 (1.417) | ≈ 0.00937 |

**V14 is the best single submission candidate.** If the gate effect carries over, it should beat V8's 0.00935.

## Where the gate costs locally (same pattern as V8)

| Test | V14 vs V13 | Comfort, V13 → V14 |
|---|---:|---:|
| `train_7/singapore_6` | +6.35% | 0.00000 → 0.00034 |
| `train_7/minneapolis_1` | +1.30% | 0.00064 → 0.00112 (undoes the V13 fix) |
| `train_7/denver_5` | +1.01% | 0.00003 → 0.00014 |
| `train_8/phoenix_4` | +0.75% | 0.00003 → 0.00014 |
| `singapore_7`, `atlanta_5`, `minneapolis_5`, `stress_4/singapore_5` | +0.65 to +0.77% each | small comfort spikes |

## Where it helps

| Test | V14 vs V13 | Note |
|---|---:|---|
| `phoenix_8` | −1.79% | |
| `singapore_8` | −1.61% | comfort 0.00012 → 0.00001; the whitened gate removes V13's unwhitened 0.978 false flags here |
| `phoenix_3` | −1.38% | |
| `stress_6/fairbanks_6` | −1.35% | |
| `fairbanks_4` | −0.97% | |
| `minneapolis_8` | −0.85% | |

## If there is room for one more iteration

The gate's local losses all come from comfort spikes on a few tests, `singapore_6` above all. Give the 0.960 rung a comfort safety cap: drop back to the 0.978 rung when the zone is within 0.5 K of `comfort_hi` during occupied hours. That could keep the hidden-set gain without the `singapore_6` spike. Validate it on the full train30 suite, not 7 days.
