"""Bộ chấm nhanh để phát triển policy (chạy trên máy chủ, cwd = starter-kit).

    python eval.py <policy.py> [--steps 8640] [--par 30] [--only b1/fairbanks_1,b5/singapore_4]
                   [--set KEY=VAL ...] [--tag name]

In điểm từng kịch bản (giống leaderboard: -mean reward) và tách phần phạt theo
comfort / năng lượng / carbon và theo khung giờ (ngày làm việc, đêm, cuối tuần).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

SHIM = "/home/sbrunner/sbrunner/shim"
sys.path.insert(0, SHIM)
sys.path.insert(1, "/home/sbrunner/sbrunner")


def run_one(job):
    policy_file, scenario, steps, overrides = job
    import numpy as np
    from smart_buildings.evaluate import (SimulationTracker, create_building_meta_data,
                                          get_policy_action, load_hybrid_environment, validate_action)
    import worker
    t0 = time.time()
    key = f"{scenario.parent.name}/{scenario.name}"
    try:
        cls = worker.load_policy_class(Path(policy_file).parent, Path(policy_file).name)
        env = load_hybrid_environment(scenario / "config.gin")
        tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, scenario)
        spec = env.action_spec()
        policy = cls(meta, spec)
        for k, v in overrides.items():
            setattr(policy, k, v)
        names = list(meta["observation_field_names"])
        i_hs, i_hc = names.index("hod_sin_000"), names.index("hod_cos_000")
        i_ds, i_dc = names.index("dow_sin_000"), names.index("dow_cos_000")
        tracker.reset()
        obs = tracker.last_obs
        buckets = {}
        w_p, w_e, w_c = tracker.productivity_weight, tracker.energy_weight, tracker.carbon_weight
        for i in range(steps):
            hour = (math.atan2(obs[i_hs], obs[i_hc]) % (2 * math.pi)) * 24 / (2 * math.pi)
            day = int((math.atan2(obs[i_ds], obs[i_dc]) % (2 * math.pi)) * 7 / (2 * math.pi) + 1e-6) % 7
            cat = "weekend" if day >= 5 else ("day" if 6 <= hour < 19 else "night")
            action = validate_action(get_policy_action(policy, obs), spec)
            obs, _, term, trunc, _ = tracker.step(action)
            c = tracker.reward_components[-1]
            b = buckets.setdefault(cat, [0.0, 0.0, 0.0])
            b[0] += -w_p * c["normalized_productivity_regret"]
            b[1] += w_e * c["normalized_energy_cost"]
            b[2] += w_c * c["normalized_carbon_emission"]
            if term or trunc:
                break
        n = len(tracker.rewards)
        r = np.asarray(tracker.rewards, float)
        return {"scenario": key, "score": float(-r.mean()), "steps": n,
                "parts": {k: [x / n for x in v] for k, v in buckets.items()},
                "seconds": round(time.time() - t0, 1)}
    except BaseException as exc:  # noqa: BLE001
        return {"scenario": key, "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-1500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--par", type=int, default=30)
    ap.add_argument("--only", default="")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    root = Path("smart_buildings/training_scenarios")
    scen = sorted(p.parent for p in root.glob("*/*/config.gin"))
    if a.only:
        want = [w.replace("b", "building_train_", 1) if w.startswith("b") and w[1].isdigit() else w
                for w in a.only.split(",")]
        scen = [s for s in scen if f"{s.parent.name}/{s.name}" in want]
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)
    t0 = time.time()
    with Pool(min(a.par, len(scen))) as pool:
        res = pool.map(run_one, [(a.policy, s, a.steps, overrides) for s in scen], chunksize=1)
    ok = [r for r in res if "score" in r]
    for r in sorted(res, key=lambda r: r["scenario"]):
        if "error" in r:
            print("ERR", r["scenario"], r["error"]); print(r["trace"]); continue
        p = r["parts"]
        tot = [sum(p[c][j] for c in p) for j in range(3)]
        print(f"{r['scenario']:34s} {r['score']:.5f}  comf {tot[0]:.5f} en {tot[1]:.5f} co2 {tot[2]:.5f} | "
              + " ".join(f"{c}:{sum(p[c]):.4f}" for c in ("day", "night", "weekend") if c in p)
              + f"  {r['seconds']}s")
    if ok:
        mean = sum(r["score"] for r in ok) / len(ok)
        comps = [sum(sum(r["parts"][c][j] for c in r["parts"]) for r in ok) / len(ok) for j in range(3)]
        cats = {c: sum(sum(r["parts"].get(c, [0, 0, 0])) for r in ok) / len(ok) for c in ("day", "night", "weekend")}
        print(f"MEAN {a.tag} n={len(ok)} score={mean:.5f} comfort={comps[0]:.5f} energy={comps[1]:.5f} "
              f"carbon={comps[2]:.5f} | day={cats['day']:.5f} night={cats['night']:.5f} "
              f"weekend={cats['weekend']:.5f} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
