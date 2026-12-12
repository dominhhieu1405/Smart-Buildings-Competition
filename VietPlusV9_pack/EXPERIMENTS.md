# Round 4 Experiments (V8 -> V9)

All screening runs used 7-day (`--steps 2016`) evaluations on `hot8` (5 hot/humid train + 3 unseen hot stress buildings) and `cold6` (3 cold high-weight train/hard + 3 unseen cold stress buildings). Zero training or tuning was performed on `building_stress_1..6`.

| Experiment | Change vs `V9_clean` | `hot8` train(5) | `hot8` stress(3) | `cold6` stress+hard | Verdict |
|---|---|---:|---:|---:|---|
| **`V9_clean` (Selected as V9)** | V5 + V8 smooth deep-gap ramp (`8.5/15.0 K, 0.40, 0.60`), safe `gate_all.json`, dead code removed | **0.00746** (`comf 0.00006`) | **0.00378** (`comf 0.00001`) | `s1=0.00838, s2=0.00994, s6=0.00125, t7f=0.05298, t7m=0.02303, t1f=0.03818` | **KEEP (0 regressions)** |
| `R4_A` | Scale-invariant whitened gate (`0.980/0.987`) | 0.00745 | 0.00380 | — | Reject (worse on unseen stress) |
| `R4_A2` | Scale-invariant whitened gate (`0.955/0.972`) | 0.00746 | 0.00381 | — | Reject (`s5/atl7` comf spike) |
| `R4_G1` | Safe `gate_all.json` + 2-rung cool ladder (`0.960/+2K, 0.987/None`) | 0.00745 | 0.00380 | — | Reject (`s4/sg5` & `s5/atl7` comf spike) |
| `R4_G2` | `V9_clean` + online Tilted Bayes (`pe>=0.95 -> +2K` cool) | 0.00746 | 0.00378 | — | Reject (flat train, `+0.00001` on `s5/atl7`; heavy-tail AHU transients cap LR at 4.58) |
| `R4_C1` | Smooth precool ramp `05:00–05:51` | 0.00742 | 0.00379 | — | Reject (shifts 16c precool into 18c day on `s3/phx5`, `phx4`, `sg6`) |
| `r4_subcool` | 05:00 subcooling (-2.0 K) | worse (`phx5 0.01287`) | worse (`s3 0.00698`) | — | Reject (envelope + 30% OA loss) |
| `R4_E1` | `threshold=1.5, gap=0.3` + `n_cand` scale-norm (`Z>50`) | 0.00746 | 0.00378 | — | Reject (noise-level delta, not worth complexity) |
| `R4_ramp_mid` | Lower deep-gap ramp trigger (`5.5/9.5 K`) | — | — | `s1=0.00847 (+1.1%), s2=0.01035 (+4.1%), t1f=0.03856 (+1.0%)` | Reject (heats moderate cold nights too early at 03:00) |
