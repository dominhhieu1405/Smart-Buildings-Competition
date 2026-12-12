# Feedback on VietPlusV8 — full 46-test, 30-day results (independent re-run)

Run by us on our own machines (6 Hetzner VPS, unmodified `submission.py` from `VietPlusV8_pack.zip`, `--steps 8640`,
same simulator/kit as your `bench.py`; 46/46 finished, 0 errors). This completes your interrupted 46-test run.
V5 numbers are your own `results_v5_all46_30d.csv`; we re-ran V5 on 11 of these tests earlier and matched them to
≤0.00004, so the two columns are directly comparable.

## 1. Summary

| group | n | V5 | V8 | Δ (mean of scores) | V8 wins |
|---|---:|---:|---:|---:|---:|
| train30 | 30 | 0.006645 | **0.006624** | **−0.32%** | 18/30 |
| hard16 | 16 | 0.012015 | **0.011935** | **−0.66%** | 12/16 |
| hard, buildings the gate was trained on (b1,b2,b4,b5,b7,b8) | 10 | 0.015587 | 0.015480 | −0.68% | 9/10 |
| hard, **unseen buildings** (`building_stress_1..6`) | 6 | 0.006062 | 0.006027 | −0.58% (per-test mean −0.07%) | **3/6** |

By climate (mean of per-test Δ%): fairbanks −1.00%, denver −0.79%, phoenix −0.63%, minneapolis −0.27%,
atlanta **+0.25%**, singapore **+0.54%**.

Your 7-day screening predicted ~−1% on both suites; the 30-day full run gives −0.3% (train) and −0.7% (hard).

## 2. Interpretation

1. **The smooth deep-gap preheat ramp is the reliable part of V8.** Gains are concentrated in cold climates:
   `hard/building_train_7/fairbanks_1` −1.13%, `hard/building_stress_2/denver_1` −1.74%, `train/building_train_2/fairbanks_2` −2.18%,
   `train/building_train_4/fairbanks_4` −2.41%, `hard/building_stress_6/fairbanks_6` −2.50%, `hard/building_train_4/denver_1` −1.25%.
2. **The new whitened gate + 2-step cooling ladder is mixed and does not transfer cleanly to unseen buildings.**
   Good: `train/building_train_4/phoenix_8` −3.48%, `train/building_train_7/phoenix_3` −2.24%.
   Bad: `train/building_train_7/singapore_6` **+4.15%**, `hard/building_stress_5/atlanta_7` **+2.81%**,
   `train/building_train_8/singapore_7` +0.74%, `train/building_train_4/atlanta_5` +0.58%, `hard/building_stress_4/singapore_5` +0.63%.
   On the 6 unseen stress buildings V8 wins only 3/6 (per-test mean −0.07%). The gate is trained on the same 6 training
   buildings that make up train30 and 10 of hard16, so those numbers are in-sample for the gate; the unseen-building
   group is the honest proxy for the Kaggle hidden set, and there the gate change is roughly neutral-to-negative.
3. Expected Kaggle impact of V8 vs V5: within LB noise (≈0.00002–0.00005 better at most).

## 3. Ablations we ran on V5 (30 days, 6 tests: t1/fb1, t8/fb8, t4/den2, t8/phx4, h/t1/mn1, h/t7/fb1)

Score change when the mechanism is **removed** (positive = the mechanism helps):

| test | no 240 K night floor (Viet1004 night) | drift clip 8→5 K | no afternoon release | no deep-gap preheat |
|---|---:|---:|---:|---:|
| train/building_train_1/fairbanks_1 | 0.0% | +2.3% | 0.0% | +1.9% |
| train/building_train_8/fairbanks_8 | −0.3% | +0.3% | 0.0% | +1.1% |
| train/building_train_4/denver_2 | +0.2% | +0.2% | 0.0% | −0.6% |
| train/building_train_8/phoenix_4 | +0.2% | 0.0% | 0.0% | 0.0% |
| hard/building_train_1/minneapolis_1 | 0.0% | +0.6% | 0.0% | +0.4% |
| hard/building_train_7/fairbanks_1 | +1.9% | **+16.3%** | 0.0% | +3.5% |
| mean | +0.3% | **+3.3%** | **0.0%** | +1.0% |

- The −8 K drift clip is the largest single contributor; the 240 K floor adds little on top of Viet1004's night logic.
- **Afternoon empty-building release never changes the score** (bit-identical on all 6 tests) — dead code in practice.
- Drift-clip sweep: 10 K / 12 K / 15 K are identical to 8 K except −0.1% on h/t7/fb1. 8 K is already saturated; do not tune it further.

## 4. Kaggle calibration (new information)

- Our repackaged Viet1004 (`occ-e2e1-wk`) scored **0.00943** on the public LB, exactly the author's number.
  Its train30 is 0.00667–0.00669 → **LB/train30 ratio ≈ 1.41** (cpu_b was 1.46; our physics v3B 1.43).
- With ratio 1.41: Kaggle 0.0092x ⇔ train30 ≈ **0.0065**; Kaggle 0.0091x ⇔ train30 ≈ 0.00645.
  The `targets.csv` / `TASK.md` targets (train30 ≤ 0.00628) were derived with ratio 1.465 and are stricter than needed.
- V5/V8 at train30 0.00665/0.00662 ⇒ expected LB ≈ 0.0093–0.0094. Gap to 0.0092x ≈ 1.5–2% on train30.

## 5. Suggested next steps

1. Keep the smooth per-zone deep-gap ramp (V8 part 3). Consider dropping or re-validating the whitened gate + cooling ladder
   (V8 parts 1–2) with **leave-one-building-out on the stress buildings**, not only on training buildings; check singapore_6 and stress_5/atlanta_7 specifically.
2. Remove the afternoon release (no effect) to simplify.
3. Remaining gap is mainly hot/humid climates (phoenix/singapore/atlanta ≈ 75% of the train30 gap per your own breakdown) —
   that is where new mechanisms are needed; cold-climate levers (drift clip, night floor) are already saturated.

## 6. Full results

### train30
| test | group | V5 | V8 | Δ% | V5 comf | V8 comf | V5 night | V8 night |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `train/building_train_1/atlanta_2` | train | 0.00268 | 0.00266 | -0.61% | 0.00003 | 0.00003 | 0.00038 | 0.00040 |
| `train/building_train_1/denver_7` | train | 0.00151 | 0.00150 | -0.41% | 0.00005 | 0.00005 | 0.00030 | 0.00030 |
| `train/building_train_1/fairbanks_1` | train | 0.04224 | 0.04205 | -0.44% | 0.00068 | 0.00078 | 0.01045 | 0.01030 |
| `train/building_train_1/phoenix_5` | train | 0.01417 | 0.01410 | -0.51% | 0.00016 | 0.00011 | 0.00110 | 0.00110 |
| `train/building_train_1/singapore_8` | train | 0.00617 | 0.00610 | -1.15% | 0.00007 | 0.00001 | 0.00040 | 0.00040 |
| `train/building_train_2/atlanta_3` | train | 0.00271 | 0.00272 | +0.38% | 0.00002 | 0.00003 | 0.00007 | 0.00010 |
| `train/building_train_2/denver_8` | train | 0.00355 | 0.00354 | -0.39% | 0.00007 | 0.00006 | 0.00120 | 0.00120 |
| `train/building_train_2/fairbanks_2` | train | 0.01023 | 0.01001 | -2.18% | 0.00019 | 0.00008 | 0.00423 | 0.00410 |
| `train/building_train_2/phoenix_6` | train | 0.00700 | 0.00702 | +0.22% | 0.00002 | 0.00004 | 0.00075 | 0.00080 |
| `train/building_train_2/singapore_1` | train | 0.00461 | 0.00462 | +0.26% | 0.00001 | 0.00002 | 0.00041 | 0.00040 |
| `train/building_train_4/atlanta_5` | train | 0.00609 | 0.00612 | +0.58% | 0.00000 | 0.00004 | 0.00037 | 0.00040 |
| `train/building_train_4/denver_2` | train | 0.00477 | 0.00472 | -1.09% | 0.00020 | 0.00019 | 0.00140 | 0.00150 |
| `train/building_train_4/fairbanks_4` | train | 0.00105 | 0.00103 | -2.41% | 0.00002 | 0.00003 | 0.00026 | 0.00030 |
| `train/building_train_4/phoenix_8` | train | 0.00115 | 0.00111 | -3.48% | 0.00002 | 0.00002 | 0.00018 | 0.00020 |
| `train/building_train_4/singapore_3` | train | 0.00640 | 0.00639 | -0.18% | 0.00001 | 0.00001 | 0.00058 | 0.00060 |
| `train/building_train_5/atlanta_6` | train | 0.00400 | 0.00401 | +0.15% | 0.00001 | 0.00001 | 0.00016 | 0.00020 |
| `train/building_train_5/denver_3` | train | 0.00341 | 0.00337 | -1.07% | 0.00014 | 0.00012 | 0.00065 | 0.00070 |
| `train/building_train_5/fairbanks_5` | train | 0.00131 | 0.00132 | +0.39% | 0.00001 | 0.00002 | 0.00004 | 0.00000 |
| `train/building_train_5/phoenix_1` | train | 0.00194 | 0.00195 | +0.56% | 0.00007 | 0.00009 | 0.00034 | 0.00030 |
| `train/building_train_5/singapore_4` | train | 0.00526 | 0.00523 | -0.67% | 0.00005 | 0.00002 | 0.00041 | 0.00040 |
| `train/building_train_7/atlanta_8` | train | 0.00568 | 0.00564 | -0.80% | 0.00005 | 0.00006 | 0.00184 | 0.00180 |
| `train/building_train_7/denver_5` | train | 0.00399 | 0.00400 | +0.19% | 0.00004 | 0.00014 | 0.00008 | 0.00010 |
| `train/building_train_7/fairbanks_7` | train | 0.00700 | 0.00703 | +0.49% | 0.00005 | 0.00012 | 0.00189 | 0.00200 |
| `train/building_train_7/phoenix_3` | train | 0.00509 | 0.00498 | -2.24% | 0.00003 | 0.00004 | 0.00013 | 0.00010 |
| `train/building_train_7/singapore_6` | train | 0.00526 | 0.00548 | +4.15% | 0.00005 | 0.00028 | 0.00040 | 0.00040 |
| `train/building_train_8/atlanta_1` | train | 0.00396 | 0.00395 | -0.33% | 0.00003 | 0.00003 | 0.00149 | 0.00160 |
| `train/building_train_8/denver_6` | train | 0.00295 | 0.00294 | -0.37% | 0.00002 | 0.00004 | 0.00005 | 0.00010 |
| `train/building_train_8/fairbanks_8` | train | 0.02067 | 0.02055 | -0.58% | 0.00011 | 0.00010 | 0.00781 | 0.00760 |
| `train/building_train_8/phoenix_4` | train | 0.00932 | 0.00937 | +0.57% | 0.00003 | 0.00014 | 0.00099 | 0.00100 |
| `train/building_train_8/singapore_7` | train | 0.00517 | 0.00521 | +0.74% | 0.00000 | 0.00006 | 0.00044 | 0.00050 |

### hard16
| test | group | V5 | V8 | Δ% | V5 comf | V8 comf | V5 night | V8 night |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hard/building_stress_1/minneapolis_2` | unseen_building | 0.00720 | 0.00719 | -0.06% | 0.00010 | 0.00012 | 0.00121 | 0.00120 |
| `hard/building_stress_2/denver_1` | unseen_building | 0.01426 | 0.01401 | -1.74% | 0.00018 | 0.00015 | 0.00703 | 0.00680 |
| `hard/building_stress_3/phoenix_5` | unseen_building | 0.00669 | 0.00672 | +0.47% | 0.00003 | 0.00008 | 0.00077 | 0.00080 |
| `hard/building_stress_4/singapore_5` | unseen_building | 0.00459 | 0.00462 | +0.63% | 0.00001 | 0.00004 | 0.00035 | 0.00030 |
| `hard/building_stress_5/atlanta_7` | unseen_building | 0.00137 | 0.00141 | +2.81% | 0.00005 | 0.00010 | 0.00037 | 0.00040 |
| `hard/building_stress_6/fairbanks_6` | unseen_building | 0.00227 | 0.00221 | -2.50% | 0.00004 | 0.00004 | 0.00096 | 0.00090 |
| `hard/building_train_1/minneapolis_1` | hard_known_building | 0.02429 | 0.02416 | -0.54% | 0.00019 | 0.00021 | 0.00614 | 0.00600 |
| `hard/building_train_2/denver_1` | hard_known_building | 0.00705 | 0.00698 | -0.98% | 0.00012 | 0.00010 | 0.00292 | 0.00280 |
| `hard/building_train_2/minneapolis_8` | hard_known_building | 0.00474 | 0.00470 | -0.93% | 0.00008 | 0.00005 | 0.00168 | 0.00170 |
| `hard/building_train_4/denver_1` | hard_known_building | 0.00886 | 0.00875 | -1.25% | 0.00007 | 0.00007 | 0.00331 | 0.00320 |
| `hard/building_train_4/minneapolis_5` | hard_known_building | 0.00391 | 0.00393 | +0.47% | 0.00001 | 0.00005 | 0.00017 | 0.00020 |
| `hard/building_train_5/fairbanks_3` | hard_known_building | 0.01232 | 0.01224 | -0.66% | 0.00028 | 0.00028 | 0.00295 | 0.00280 |
| `hard/building_train_7/atlanta_1` | hard_known_building | 0.00602 | 0.00601 | -0.20% | 0.00005 | 0.00006 | 0.00176 | 0.00180 |
| `hard/building_train_7/fairbanks_1` | hard_known_building | 0.04973 | 0.04917 | -1.13% | 0.00178 | 0.00213 | 0.01510 | 0.01360 |
| `hard/building_train_7/minneapolis_1` | hard_known_building | 0.03267 | 0.03262 | -0.15% | 0.00057 | 0.00111 | 0.00944 | 0.00860 |
| `hard/building_train_8/minneapolis_3` | hard_known_building | 0.00626 | 0.00624 | -0.41% | 0.00004 | 0.00007 | 0.00223 | 0.00220 |

(Machine-readable: `V8_vs_V5_all46_30d.csv`, columns include energy, carbon, day, night, weekend for V8.)
