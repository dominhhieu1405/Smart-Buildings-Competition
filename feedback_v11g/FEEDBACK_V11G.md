# V11G = VietPlusV11 + V8's exact whitened gate — 46-test, 30-day results

V11G was built by us and is now the submission candidate. The tested file is `E:\PythonProject\HVAC\submit_v11g\submission.py`, md5 `2e55a55b…`. All 46 tests ran for 30 days with 0 errors.

## Why this combination

The real LB scores show which changes help on the hidden set:

| Version | What it adds | LB |
|---|---|---:|
| V9 | V5 + deep-gap ramp, old gate | 0.00939 |
| V10 / V11 | V9 + cooling gain + JIT heat ramp + gap-coupled lead | 0.00937 |
| **V12** | V11 + **always-3 h deep lead** + **band-guarded cooling gain 0.84** | **0.00941**, worse |
| V8 | V5 + **whitened gate + cool ladder [0.960 +2 K, 0.978 free]** | **0.00935**, best |

V13 and V14 both inherit V12's two changes, which the LB says do not help. So V11G takes only the parts the LB confirmed: V11 plus V8's gate. The weight blob is byte-identical to V8's (md5 match). The code differs from V11 only in the gate block and `"whiten": true`.

## Results

| Group | **V11G** | V11 | V14 | V8 | V10 |
|---|---:|---:|---:|---:|---:|
| train30 | **0.006603** | 0.006613 | 0.006615 | 0.006624 | 0.006612 |
| hard16 | **0.011868** | 0.011899 | 0.011924 | 0.011935 | 0.011887 |
| unseen stress 6 | 0.005987 | **0.005968** | 0.006012 | 0.006027 | 0.005982 |
| all 46 | **0.008435** | 0.008452 | 0.008462 | 0.008471 | 0.008447 |

V11G is the best train30 of any version tested so far.

Win/loss counts:

| V11G vs | train30 | hard16 |
|---|---:|---:|
| V11 | −0.15% (17 W / 8 L) | −0.26% |
| V14 | −0.18% (17 W / 5 L) | −0.47% (14 W / 1 L) |
| V8 | −0.31% (21 W / 3 L) | −0.56% |

## Expected LB

| Assumption | Expected LB |
|---|---:|
| Usual ratio (× 1.415) | ≈ 0.00934 |
| Gate keeps V8's hidden-set ratio (1.4115) | ≈ 0.00932 |

## Known cost

As in V8 and V14, the whitened gate adds comfort spikes on a few humid or mild tests:

| Test | V11G vs V11 | Comfort, V11 → V11G |
|---|---:|---:|
| `train_7/singapore_6` | +3.5% | 0.00000 → 0.00019 |
| `singapore_7` | +0.8% | |
| `stress_2/denver_1` | +0.6% | |

The LB has shown this trade to be worth it.
