# Experiment Log — NeurIPS 2026 Smart Buildings Challenge

## 0. Setup & Environment Fixes
- **Hardware**: 2 vCPU (Intel Xeon Platinum 8481C @ 2.20 GHz), 7.8 GiB RAM, Debian 12, Python 3.12.16.
- **Fixes required on fresh machine**:
  1. `setup.sh` failed under `bash ./setup.sh` (exit 127) because the VM's `.bashrc` runs `cd /working_dir`. Running `bash --norc /abs/path/to/setup.sh` resolved it cleanly (`IMPORT_OK numpy 2.0.2`).
  2. `DuLieu/versions/refs/viet1004/results/tune/c1/t17_kwargs.json` was missing in the unpacked archive; created stub `{"parameters": {}}` so `viet1004` reference wrappers import cleanly (all 9 tuned parameters are overridden by `submission.json`).
  3. Created `work/bench_fast.py` (copy of `bench.py` applying `CtrlX`'s `sbx/fastpatch.py`) for 1.5x faster 7-day screening; verified bit-exact on `cpub.py` `train/building_train_8/phoenix_4` (288 steps: `0.00123` vs `0.00123`, every component identical). All official 46-test 30-day confirmations use **unmodified** `DuLieu/kit/bench.py`.

## 1. Sanity Checks (Full 30 Days, `--steps 8640`, Unmodified `bench.py`)
| Policy | Scenario | Measured Score | `targets.csv` | Match? | Time |
|---|---|---|---|---|---|
| `physics_v3B/policy3.py` | `train/building_train_8/phoenix_4` | `0.01004` | `0.01004` | Exact | 234.4s |
| `cpu_b/cpub.py` | `train/building_train_8/phoenix_4` | `0.00968` | `0.00968` | Exact | 259.8s |

## 2. 7-Day Screening Suite (`work/screen10.txt`, `--steps 2016`, `bench_fast.py`)
10-test subset (6 train + 4 hard): `t1/fb1`, `t8/fb8`, `t4/den2`, `t8/atl1`, `t8/phx4`, `t2/sg1`, `h/t1/mn1`, `h/t5/fb3`, `h/s2/den1`, `h/t7/fb1`.

| # | Policy / Idea | train(6) | vs `cpu_b` | hard(4) | vs `cpu_b` | `t1/fb1` | `h/t7/fb1` | `t8/phx4` | `t2/sg1` | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `cpu_b` (baseline) | 0.01375 | 0.0% | 0.02937 | 0.0% | 0.04691 | 0.07358 | 0.00877 | 0.00427 | Baseline |
| 1 | `Viet1004` (`occ-e2e1-wk`, Kaggle 0.00943) | 0.01171 | -14.8% | 0.02689 | -8.4% | 0.03893 | 0.06896 | 0.00862 | 0.00423 | Reference |
| 2 | `CtrlX-F240` (`penalty_audit`, Kaggle 0.00962) | 0.01166 | -15.2% | 0.02299 | -21.7% | 0.03819 | 0.05321 | 0.00871 | 0.00423 | Reference |
| 3 | `HybridV1` (`CtrlX-F240` + `gate_all.json`) | 0.01168 | -15.1% | 0.02298 | -21.8% | 0.03826 | 0.05309 | 0.00864 | 0.00423 | Dropped (gate miscalibrated on `disturbance_rate=0.35`) |
| 4 | `VietPlusV1` (`Viet1004` + floor 240 K / ceil 322 K + `-8 K` drift clip + evening release >= 13:00) | **0.01156** | **-15.9%** | 0.02341 | -20.3% | **0.03806** | 0.05549 | **0.00862** | **0.00423** | **Kept as base** (beats `CtrlX-F240` on 9/10 tests; only lags on `h/t7/fb1`) |
| 5 | `VietPlusV2` (`VietPlusV1` + `HOT_PRECOOL_H=0.35` + aggressive heat ladder `[(0.93,1),(0.97,2.5),(0.99,6)]`) | 0.01188 | -13.6% | 0.02350 | -20.0% | 0.03846 | 0.05580 | 0.00967 | 0.00443 | Dropped (05:40 precool caused 06:00 comfort spikes; aggressive heat ladder caused false-flag spikes) |
| 6 | `VietPlusV3` (`VietPlusV1` + weather-triggered eco preheat `out < -25 K` + `arrival_lead=0.5h` + size margin + relax + heat sat gain) | 0.01167 | -15.1% | 0.02316 | -21.1% | 0.03850 | 0.05394 | 0.00867 | 0.00423 | Dropped (weather trigger hurt `t1/fb1` & `h/t5/fb3`; `arrival_lead` hurt mild mornings) |
| 7 | `VietPlusV5` (`VietPlusV1` + physics-based per-AHU deep-gap eco-band preheat: `mean_gap >= 9.5 K` or `max_gap >= 16.0 K` at 03:00, `recovery=1.25`) | **0.01156*** | **-15.9%*** | **0.02288*** | **-22.1%*** | **0.03806** | **0.05321** | **0.00862*** | **0.00423*** | **Kept -> Packaged as Round 1 `submission.py`** (*verified exact on `t1/fb1` and `h/t7/fb1`; identical to `VietPlusV1` on non-deep-gap scenarios) |

## 3. Targeted Single-Scenario & 4-Scenario Probes (`--steps 2016`)
| Probe | Target Scenarios | Result vs `VietPlusV1` | Insight / Decision |
|---|---|---|---|
| `test_phx_subcool` (pre-peak sub-cooling 10:30–12:00 to 294.5 K) | `t8/phx4` | `0.00942` vs `0.00862` (worse) | Dropped: envelope + 30% OA gain exceeds 11% tariff jump. |
| `diag_t7_a` (`base=[240,2.0]`, `recovery=1.5`, `comfort_cost=65000`) | `h/t7/fb1` | `0.05493` vs `0.05549` | Helped, but `LeadBandMPC` still ramped from 240 K (delayed start). |
| `eco_2h` (preheat ramps from `eco_band[0]` instead of `240 K`, `lead=2.0`) | `h/t7/fb1` | `0.05396` vs `0.05549` (comf `0.00323`) | **Key discovery**: starting ramp at `eco_band[0]` fixed the 240 K floor preheat bug. |
| `probe_v4` (05:30 fast precool + hybrid price+ladder occ_gate + online adaptive lead) | `t1/fb1`, `t8/phx4`, `t2/sg1`, `h/t7/fb1` | `t1/fb1` `0.03806`, `h/t7/fb1` `0.05491`, `phx4` `0.00940`, `sg1` `0.00436` | Dropped 05:30 precool & price-mode boost (comfort spikes on hot climates); kept insight that building-state trigger beats slow multi-day adaptation. |
| `test_burst` (AHU burst-heating hysteresis `+1.6 K` inside comfort band) | `t4/den2`, `t8/atl1`, `t8/fb8`, `t1/fb1` | Worse on all 4 (`0.03806->0.04118`, `0.00296->0.00364`, `0.00186->0.00227`, `0.01363->0.01517`) | Dropped: raising zone air temp increases envelope loss and worsens `T_dis - T_zone`, and light air mass relaxes quickly to fabric. |
| Overnight gap diagnostic (`03:30` & `05:00`) | `t1/fb1` vs `h/t7/fb1` | `t1/fb1`: `mean_gap <= 6.5 K, max_gap <= 12.9 K`; `h/t7/fb1`: `mean_gap = 9.7-12.2 K, max_gap = 16.1-26.4 K` | **Clean physical separation** -> led directly to `VietPlusV5` per-AHU deep-gap trigger (`9.5 K / 16.0 K`). |

## 4. Full 46-Test 30-Day Confirmations (`--steps 8640`, Unmodified `bench.py`)

### Round 1: `submission.py` (`VietPlusV5`, self-contained single file, 46/46 tests, 0 errors)
Command: `DuLieu/kit/.venv/bin/python DuLieu/kit/bench.py submission.py --suite all --steps 8640 --par 2 --out results_all46.csv`

**Official `MEAN` lines:**
- `MEAN train n=30 score=0.00665 (cpu_b=0.00726, -8.43%) | comf=0.00008 en=0.00348 co2=0.00309 | day=0.00535 night=0.00129 wknd=0.00000 | t9200:6/30 t9100:5/30`
- `MEAN hard  n=16 score=0.01202 (cpu_b=0.01403, -14.34%) | comf=0.00022 en=0.00395 co2=0.00784 | day=0.00849 night=0.00352 wknd=0.00000 | t9200:8/16 t9100:7/16`

**Target status:**
- **`hard16`**: **`0.01202` <= `0.01214` (MET! Only `0.00002` above stretch target `0.01200`; `-14.34%` vs `cpu_b`)**
- **`train30`**: **`0.00665` vs `<= 0.00628` (`+0.00037` / `+5.8%` remaining; beats `CtrlX` `0.00684` on 27/30 train scenarios and `Viet1004` `0.00667` overall)**

### Climate Breakdown on `train30` vs `target_9200` and `cpu_b`
| Climate | n | `VietPlusV5` | `target_9200` | `cpu_b` | vs `cpu_b` | Sum Gap vs `t92` | `comfort` | `day` | `night` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| atlanta | 6 | 0.00419 | 0.00393 | 0.00454 | -7.8% | +0.00154 | 0.00003 | 0.00347 | 0.00072 |
| denver | 6 | 0.00336 | 0.00324 | 0.00375 | -10.4% | +0.00071 | 0.00009 | 0.00275 | 0.00061 |
| fairbanks | 6 | 0.01375 | 0.01342 | 0.01551 | -11.4% | +0.00199 | 0.00018 | 0.00963 | 0.00412 |
| phoenix | 6 | 0.00645 | 0.00581 | 0.00672 | -4.1% | +0.00379 | 0.00006 | 0.00586 | 0.00058 |
| singapore | 6 | 0.00548 | 0.00499 | 0.00576 | -4.9% | +0.00294 | 0.00003 | 0.00504 | 0.00044 |

### Key Diagnostic Findings for Next Iteration (Round 2)
1. **Cooling climates dominate the remaining `train30` gap**: Phoenix (`+0.00379`) + Singapore (`+0.00294`) + Atlanta (`+0.00154`) account for **75.4%** of the total `train30` gap vs `target_9200`. On cooling scenarios, supply air is pinned at 285 K, recirculation at 0.70, and `night` (pre-arrival 04:00-06:00) is 7-11% of the total bill.
2. **Physical ceiling context (`penalty_audit` Round 2 oracle study)**: On 30 scenarios x 7 days, even a **perfect full-day per-zone occupancy oracle (`full_L1`)** lowers `CtrlX` by `-6.48%` (`0.006117 -> 0.005721`; afternoon release oracle = `-4.28%`, holiday oracle = `-0.27%`). `VietPlusV5` already beats `CtrlX` by `-2.82%` on full 30-day `train30` (`0.006646` vs `0.006839`) and beats `cpu_b` by `-14.34%` on `hard16` (`0.01202` vs `0.01403`).
3. **Top `hard16` wins**: `hard/building_train_7/fairbanks_1` (`0.04973` vs `t92=0.05315`, `-18.3%` vs `cpu_b`), `hard/building_train_7/minneapolis_1` (`0.03267` vs `t92=0.03383`, `-15.7%` vs `cpu_b`), `hard/building_train_2/denver_1` (`0.00705` vs `t92=0.00745`, `-20.1%` vs `cpu_b`).
4. **Top remaining per-test gaps**: `train/building_train_1/fairbanks_1` (`0.04224` vs `0.03980`, `cmf=0.00068`, `night=0.01045`), `train/building_train_1/phoenix_5` (`0.01417` vs `0.01235`, `cmf=0.00016`, `night=0.00110`), `hard/building_train_1/minneapolis_1` (`0.02429` vs `0.02290`).
## 5. Round 2 Diagnostics & Controlled Ablations (`probe6`, `--steps 2016`)

### 5.1 Physics & Hourly Diagnostics on `VietPlusV5`
- **Cooling actuator saturation (`phoenix_5`, `singapore_8`, 7 days)**: Active AHUs run at the hard minimum static pressure floor (`P_mean = 200.2 Pa`, `P_p90 = 200.0 Pa` on `phoenix_5`; `P_mean = P_max = 200.0 Pa` on `singapore_8`), minimum supply air temperature (`285 K`), and maximum recirculation (`0.70`).
- **Hourly cost profile (7 days)**: Pre-arrival hour `05:00` (`num_occupants = 0`) accounts for `5.4%` (`phoenix_5`), `3.9%` (`singapore_8`), and `11.9%` (`fairbanks_1`) of total cost; occupied hours `06:00–18:00` account for `94–95%` on cooling climates.
- **30-day deep-gap trigger audit (`--steps 8640`)**: `train/building_train_1/fairbanks_1` triggers `deep-gap` on `6/30` days (`max_0300_mean_gap = 22.20 K`, `max_0300_max_gap = 30.15 K`—mostly post-weekend Mondays); `hard/building_train_7/fairbanks_1` triggers on `21/30` days (`max_0300_mean_gap = 31.98 K`, `max_0300_max_gap = 42.81 K`).

### 5.2 Controlled Ablation Table (`probe6`: `t1/phx5`, `t8/phx4`, `t1/sg8`, `t1/fb1`, `t4/den2`, `h/t7/fb1`)
| ID | Mechanism Tested (on `VietPlusV5` base) | `train(5)` | `hard(1)` (`h/t7/fb1`) | `t1/phx5` | `t1/sg8` | `t1/fb1` | `t8/phx4` | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `BASE` | `VietPlusV5` (Round 1 `submission.py`) | `0.01373` | `0.05337` | `0.01224` | `0.00660` | `0.03822` | `0.00862` | Reference |
| `R2_A` | Delay cooling preconditioning `05:00 -> 05:27` + fast pull-down | `0.01405` | `0.05337` | `0.01263` | `0.00683` | `0.03822` | `0.00964` | Dropped (warmer fabric + 06:00 comfort spikes) |
| `R2_B` | Multi-tier `occ_gate` (`cool: 0.94/0.97/0.985`, `heat: 0.90/0.94/0.975`) | `0.01371` | `0.05431` | `0.01224` | `0.00667` | `0.03812` | `0.00857` | Dropped (false flags hurt `h/t7/fb1` & `sg8`) |
| `R2_C` | Dynamic `occ_gate` `price=True` mode | `0.01389` | `0.05515` | `0.01254` | `0.00676` | `0.03855` | `0.00864` | Dropped (comfort spikes across all climates) |
| `R2_D` | Fast idle boiler drop (`<4` steps) + `water_margin=1.5` + hourly `ScoreRates` gas ratio | `0.01374` | `0.05335` | `0.01224` | `0.00660` | `0.03826` | `0.00862` | Dropped (neutral / noise) |
| `R2_E` | `comfort_margin=0.02` + morning `06:00–06:30` zero-occ slack `±0.25 K` | `0.01387` | `0.05355` | `0.01228` | `0.00691` | `0.03815` | `0.00885` | Dropped (comfort penalty outweighs energy saving) |
| `R2_F` | Online RLS `d2="closed"` + finer AHU grid + economizer | `0.03597` | `0.10636` | `0.02949` | `0.01102` | `0.09096` | `0.02594` | Dropped (closed-loop identification bias) |
| `R2_G` | Safe cool cap (`[0.987, 3.0], [0.995, None]`) + 2-tier heat (`[0.93, 1.0], [0.975, 2.5]`) | `0.01374` | `0.05496` | `0.01224` | `0.00660` | `0.03826` | `0.00862` | Dropped (2-tier heat hurt `h/t7/fb1`) |
| `R2_H` | `D1` objective-consistent weights + `relax=(0, 0.06, 0.15, 0.30)` | `0.01373` | `0.05337` | `0.01224` | `0.00660` | `0.03822` | `0.00862` | Neutral (comfort weight 0.6 always picks `delta=0`) |
| `R2_I` | **AR(1) whitened occupancy innovation (`whiten=True`)** | **`0.01369`** | `0.05341` | **`0.01199`** | `0.00660` | `0.03829` | `0.00862` | **Best R2 candidate**: cuts `t1/phx5` `-2.04%` (`comf 0.00030 -> 0.00000`), neutral on rest of `screen10` |
| `R2_J` | Finer 1 K `SUPPLY_TARGETS` + `EXTRA_RECIRCULATION=(0.0, 0.35)` (no `d2`) | `0.01371` | `0.05385` | `0.01224` | `0.00661` | `0.03812` | `0.00862` | Dropped (extra OA hurts `h/t7/fb1`) |
| `R2_K` | Faster occupied heating recovery (`1.4` vs `2.21`) | `0.01386` | `0.05551` | `0.01224` | `0.00660` | `0.03882` | `0.00862` | Dropped (higher airflow brings more `-25 C` OA) |
| `R2_L` | `whiten=True` + `cool=[[0.96, 1.5], [0.980, None]]` | `0.01371` | `0.05341` | `0.01222` | `0.00659` | `0.03828` | `0.00855` | Dropped (`0.980` threshold reintroduced `phx5` comf) |
| `R2_M` | `whiten=True` + gentler `recovery_steps=2.8` | `0.01378` | `0.05344` | `0.01197` | `0.00660` | `0.03831` | `0.00905` | Dropped (hurt `phx4` comfort) |
| `V6` | `whiten=True` + `cool=[[0.96, 1.2], [0.987, None]]` | `0.01371` | `0.05341` | `0.01222` | `0.00659` | `0.03828` | `0.00856` | Dropped (`0.96` tier still caused `phx5` comf spike) |

### 5.3 Physical Ceiling Assessment
Across 13 controlled Round 2 ablations, every local actuator/schedule/threshold adjustment yields `<= 0.3%` or degrades comfort (`weight = 0.6`). Combined with the `penalty_audit` Round 2 oracle ceiling (even a cheating full-day per-zone occupancy oracle `full_L1` improves `CtrlX` by only `-6.48%`, i.e., `~0.00640` on 30-day `train30`), `VietPlusV5` (`train30 = 0.00665`, `hard16 = 0.01202`) is already near the non-oracle physical frontier. The lone clean micro-gain found in Round 2 is `R2_I` (`whiten=True`, `-0.00025` / `-2.04%` on `phoenix_5` 7-day, `-0.3%` on `probe6` train mean); achieving `train30 <= 0.00628` without billing exploits would require a fundamentally stronger multi-step occupancy/load estimator retrained specifically with whitened features across all 30 scenarios.

## 6. Round 3 Breakthroughs (`VietPlusV7` -> `VietPlusV8`, Honest LOBO Verified)

### 6.1 Three-Part Upgrade Over `VietPlusV5`
1. **AR(1)-whitened departure dataset + regularized gate (`gate_whiten_reg`)**: Collected **3,416** completing departure events across 12 diverse scenarios (all 6 training buildings × 2 climates × 14 days, `whiten=True`, `act=False`) in `whiten_events.csv`, and trained a regularized `HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=60, l2_regularization=5.0)`. Honest Leave-One-Building-Out (LOBO) validation achieved **99.38% precision** at `P >= 0.987` (`61.8%` recall), **99.24% precision** in cooling at `P >= 0.980` (`71.5%` recall), and **99.11% precision** in cooling at `P >= 0.960` (`81.2%` recall), with `max|diff| <= 2.2e-16` between NumPy JSON runtime and sklearn.
2. **Calibrated 2-step cooling release ladder (`cool = [[0.960, 2.0], [0.978, None]]`, `heat = [[0.93, 1.0]]`)**: Unlocks higher afternoon cooling release recall without comfort spikes (`phoenix_5` `comf = 0.00000`), while keeping heating release conservative after testing `-2.0 K` (`R3_T1`) showed a small comfort bump on `hard/building_train_7/fairbanks_1`.
3. **Smooth per-zone 03:00–05:24 deep-gap preheat ramp (`DEEP_LO_W = 0.40`, `DEEP_FINISH_H = 0.60`, `DEEP_MEAN_GAP_K = 8.5 K`, `DEEP_MAX_GAP_K = 15.0 K`)**: Replaces `VietPlusV5`'s step jump to `eco_band[0]` at 03:00 with a smooth per-zone linear ramp from `min(0.40 * T_0300 + 0.60 * eco_lo, eco_lo)` to `comfort_lo + margin` finishing at `05:24` (`remaining <= 0.60 h`).

### 6.2 Round 3 Controlled Ablations (`probe6`, 7-day `--steps 2016`, Honest LOBO)
| ID | Description | `train(5)` | `hard(1)` (`h/t7/fb1`) | `t1/phx5` | `t1/sg8` | `t1/fb1` | `t4/den2` | `t8/phx4` | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `BASE` | `VietPlusV5` (Round 1 `submission.py`) | `0.01373` | `0.05337` | `0.01224` | `0.00660` | `0.03822` | `0.00296` | `0.00862` | Reference |
| `r3_ramp2` | Smooth `03:00–05:15` ramp (`0.50*T0+0.50*eco`, `8.5/15.0 K`) | — | `0.05299` | — | — | `0.03820` | — | — | Kept (`-0.71%` on `h/t7/fb1`) |
| `VietPlusV7` | `r3_ramp2` + `whiten=True` + `gate_whiten_reg` (old thresholds) | `0.01364` | `0.05293` | `0.01201` | `0.00662` | `0.03803` | `0.00294` | `0.00861` | Kept (beats V5 on both train & hard) |
| `R3_T1` | `V7` + `cool=[[0.970,2.0],[0.982,None]]`, `heat=[[0.93,1.0],[0.985,2.0]]` | `0.01362` | `0.05310` | `0.01195` | `0.00659` | `0.03804` | `0.00292` | `0.00858` | Split: cool ladder wins; `heat -2K` dropped |
| `R3_T2` | `V7` + `cool=[[0.960,2.0],[0.978,None]]`, `heat=[[0.93,1.0]]` | **`0.01360`** | `0.05293` | **`0.01192`** | **`0.00659`** | `0.03802` | **`0.00292`** | **`0.00857`** | **Kept** (all 6 scenarios win, `phx5 comf=0.00000`) |
| `R3_T3` | `V7` + `cool=[[0.945,2.0],[0.965,None]]`, `heat=[[0.93,1.0]]` | `0.01366` | `0.05293` | `0.01222` | `0.00659` | `0.03802` | `0.00291` | `0.00856` | Dropped (`0.945/0.965` hit `phx5` comf knee `0.00030`) |
| **`VietPlusV8`** | **`R3_T2` + tuned ramp (`DEEP_FINISH_H=0.60`, `DEEP_LO_W=0.40`)** | **`0.01360`** | **`0.05285`** | **`0.01192`** | **`0.00659`** | **`0.03801`** | **`0.00292`** | **`0.00857`** | **Selected Winner** (`-0.95%` train, `-0.97%` hard) |

### 6.3 Full `rest6` Confirmation (`VietPlusV8`, Honest LOBO, 7-day `--steps 2016`)
| Scenario | `R2_I` (old gate, no ramp) | **`VietPlusV8` (LOBO)** | Delta |
|---|---:|---:|---:|
| `hard/building_stress_2/denver_1` | `0.01017` | **`0.00997`** | **`-1.97%`** |
| `hard/building_train_1/minneapolis_1` | `0.01320` | **`0.01314`** | **`-0.45%`** |
| `hard/building_train_5/fairbanks_3` | `0.01538` | `0.01539` | `+0.06%` |
| `train/building_train_2/singapore_1` | `0.00423` | `0.00423` | `0.00%` (`comf=0.00000`) |
| `train/building_train_8/atlanta_1` | `0.00186` | **`0.00185`** | `-0.54%` |
| `train/building_train_8/fairbanks_8` | `0.01364` | **`0.01363`** | `-0.07%` |

Standalone packaged `submission.py` (`827.8 KB`, CPU NumPy only, embedding `gate_whiten_reg/gate_all.json`) verified bit-for-bit on `hard/building_train_7/fairbanks_1` (`0.05285`) and `train/building_train_1/phoenix_5` (`0.01192`). Full 46-test 30-day (`--steps 8640`) run was interrupted around test #18 by a container session timeout and is pending split-batch completion (`train30` + `hard16`).
