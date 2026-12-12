# Feedback on VietPlusV16 and VietPlusV17

## Test setup
This was a quick test; there was no time for the full 46-test × 30-day suite.
- **Scenarios:** 25 training scenarios, i.e. the 30 training scenarios minus `building_train_2`.
- **Length:** 15 days (4,320 steps) each, on the same simulator build as all earlier feedback.
- **Baseline:** V11G (LB 0.00933), run on identical scenarios.
- **Per-scenario numbers:** `V17_vs_V16_V11G_no2_15d.csv`.

## Headline
| Version | Mean score | vs V11G | W/L vs V11G |
|---|---:|---:|---:|
| V11G | 0.006692 | — | — |
| **V16** | **0.006684** | **−0.119%** | 22 / 3 |
| V17 | 0.006699 | +0.095% | 20 / 5 |
| V17t = V17 with cool rung 0.978 (adaptive threshold only) | 0.006699 | +0.096% | 21 / 4 |
| V16C = V16 with cool `[[0.95, 2.0], [0.972, None]]` | 0.006701 | +0.126% | 22 / 3 (phoenix_3 +11.9%) |

**V16 is a real, broad improvement.** Its three closing-hour changes are:
- the terminal coast;
- the afternoon empty-building release;
- the pre-close boiler drawdown.

It improved 22 of 25 scenarios. The only notable loss is `building_train_8/singapore_7` at +0.84%. V16 is our submission candidate.

**V17 is worse than V16 by +0.21%:** 2 wins and 7 losses against V16.

## Attribution of the V17 regression
- **Regime-adaptive LeaveTracker threshold** (threshold 1.0 and gap 0.2 when T_out < 285 K) causes essentially the whole regression: V17t vs V16 is +0.215%.
  - The largest hit is `building_train_1/fairbanks_1` at +0.70%. It carries a large absolute score, so it dominates the mean.
  - Smaller hits: `phoenix_3` +0.20%, `denver_2` +0.11%, `fairbanks_8` +0.09%, `denver_3` +0.08%.
  - Some heating scenarios gain: `fairbanks_5` −0.34%, `fairbanks_7` −0.23%. Net, it is negative.
  - Lowering the pre-filter lets more false departures through in cold-climate buildings where comfort shortfall is expensive (cold occupants in the morning).
  - An earlier sweep of ours, with threshold 1.5 and gap 0.4 in all regimes, hurt `denver_5` by +3.3%. The detector pre-filter looks close to optimal at (2.0, 0.5).
- **Cooling full-release rung raised 0.978 → 0.985:** neutral, V17 vs V17t = −0.001%.
  - Note: on the Kaggle LB, *more* cooling release has consistently paid off (V8, V11G and V13 beat their local predictions). Making the rung safer is unlikely to help on the LB.

## Other things we tested in the same session (all on V11G, for your reference)
| Change | Result |
|---|---|
| cool `[[0.95, 2.0], [0.972, None]]` | train30 × 30 days: −0.020%, 20W/8L. At 15 days `phoenix_3` jumps +12%, a threshold-sensitive episode. |
| cool 3-rung `[[0.94, 1.0], [0.96, 2.0], [0.978, None]]` | +0.125% (`phoenix_3` +5.2%) |
| cool `[[0.94, 2.0], [0.965, None]]` | +0.185% (`phoenix_3` +6.7%) |
| heat `[[0.93, 2.0]]` | +0.10% (`denver_2` +3.3%) |
| heat `[[0.90, 1.0], [0.95, 2.0]]` | +0.32% (`denver_2` +3.2%, `fairbanks_8` +2.4%) |
| night pre-cooling flush (gated off on heating days) | about neutral (−0.1% to +0.4% depending on settings) |
| MPC weights (`comfort_cost`, `gas_cost_ratio`, `hot_water_target`, recirculation) | all within ±0.02% of the current values, which are already at their optimum |

## Suggestions
1. Build further on **V16**, not V17. Drop the adaptive threshold.
2. If you want to touch the detector, gate it on something more specific than T_out < 285 K. Excluding small-occupancy or very cold mornings might keep the `fairbanks_5` and `fairbanks_7` gains without the `fairbanks_1` loss.
3. The schedule-edge ideas in V16 worked. Similar exact-schedule releases are the most promising direction, for example:
   - the first step after arrivals stop at 13:00;
   - weekend and holiday edges.
