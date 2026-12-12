# V11H = V11G with the cooling-regime gain disabled — 46-test, 30-day results

V11H was built by us. It differs from V11G in exactly one line: `RESP_COOL = response_scale (0.7889)` instead of `0.82`. All 46 tests ran for 30 days with 0 errors.

## Results

| Group | V11H | **V11G** | V15 | V8 |
|---|---:|---:|---:|---:|
| train30 | 0.006608 | **0.006603** | 0.006613 | 0.006624 |
| hard16 | 0.011871 | **0.011868** | 0.011926 | 0.011935 |
| unseen stress 6 | 0.005990 | **0.005987** | 0.006015 | 0.006027 |
| all 46 | 0.008439 | **0.008435** | 0.008461 | 0.008471 |

V11H vs V11G by group:

| Group | Difference | Wins / losses |
|---|---:|---:|
| train30 | +0.07% | 5 W / 12 L |
| hard16 | +0.03% | 3 W / 6 L |
| all 46 | +0.05% | 8 W / 18 L |

## Reading

The cooling gain 0.82 is a trade-off between climates, not a pure loss:

| Climate | V11H vs V11G |
|---|---:|
| phoenix | −0.71% (gain recovered, e.g. `phoenix_8` −3.5%, `phoenix_1` −1.0%) |
| atlanta | +0.16% |
| denver | +0.20% |
| minneapolis | +0.13% |
| singapore | +0.21% |
| fairbanks | +0.07% |

In mild climates the cooling days use the gain well. Only the very hot phoenix tests lose from it. Net over train30 the gain is worth about 0.07%, so **V11G stays the pick**.

## Possible refinement (not tested)

Apply `RESP_COOL = 0.82` only when outside air is below about 305 K, and fall back to `response_scale` in extreme heat. This would keep the mild-climate gains and recover the phoenix losses. Expected benefit is small (≤ 0.1% train30).
