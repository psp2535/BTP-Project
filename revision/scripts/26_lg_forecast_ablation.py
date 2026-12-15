"""Forecast ablation of the learned method (response to Reviewer 2, Point 7).

The main benchmark measures the value of traffic information with TD-ACO only
(static speeds, historical profile, TCFMu forecast, realised speeds). This script
runs LG-ACO, exactly as in the paper (uniform-trail network, policy seed 0,
strength config.LG_STRENGTH, trails, 20 ants x 100 iterations), with the same four
levels of traffic information on the same 90 test instances and the same three
colony seeds (seed = 1000 * instance seed + colony seed, as in 06_benchmark.py).

Nothing is retrained: the visibility network reads its inputs from the planner's
own cost tensors, so with another speed table it simply receives other inputs.
The run with the TCFMu forecast repeats "LG-ACO" of the main benchmark and is
checked against results/benchmark.csv (it must reproduce every cost exactly).

usage: python 26_lg_forecast_ablation.py [n_jobs]
Outputs (new folder, nothing existing is touched):
  results_lgforecast/cache/*.pkl      one file per instance (resumable)
  results_lgforecast/lg_forecast.csv  one row per instance x method x colony seed
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REV)
OUT = os.path.join(REV, "results_lgforecast")

POLICY_SEED = 0
ACO_SEEDS = (0, 1, 2)
N_INST = 3
SIZES = (20, 50, 100)
# method -> traffic information the planner (and hence the network) receives
METHODS = {
    "LG-ACO (static)": "static",
    "LG-ACO (profile)": "profile",
    "LG-ACO": "tcfmu",
    "LG-ACO (oracle)": "oracle",
}
KEEP = ("fuel", "dur", "dist", "fixed", "travel", "ff_time", "dist_cong", "dist_mod", "overtime", "n_late",
        "maxdur", "nveh", "served", "cost", "co2")


def work(day, period, n, iseed):
    cache = os.path.join(OUT, "cache", f"d{day}_{period}_n{n}_s{iseed}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import torch
    torch.set_num_threads(1)
    from lgaco import config as C
    from lgaco.aco import Planner, evaluate
    from lgaco.instance import build_tensors, make_instance
    from lgaco.network import load_network
    from lgaco.policy import load_policy, residual_for

    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
    inst = make_instance(net, day, period, n, D=4, seed=iseed)
    key = f"{day}_{period}"
    ve_real = net.edge_speed(W["oracle_" + key]).tolist()
    vff_e = net.edge_speed(W["vff_" + key][:, None])[:, 0]
    net_pol, _ = load_policy(os.path.join(C.CACHE_DIR, f"policy_gnn_s{POLICY_SEED}.pt"))
    rows = []
    for method, info in METHODS.items():
        tens = build_tensors(net, inst, W[f"{info}_{key}"], time_dependent=info != "static")
        pl = Planner(inst, tens)
        fcc, fst, fen = (C.LG_STRENGTH * x for x in residual_for(net_pol, pl, emb["z"]))
        pl.set_residual((fcc, fst, fen))
        for s in ACO_SEEDS:
            t0 = time.perf_counter()
            out = pl.run(seed=1000 * iseed + s, alpha=C.ACO["alpha"])
            sec = time.perf_counter() - t0
            ev = evaluate(net, inst, tens, out["routes"], ve_real, vff_e)
            cls = [int(inst.g_cls[g]) for g, _ in out["routes"]]
            rows.append(dict(inst=inst.name, day=day, period=period, n=n, iseed=iseed, method=method, aco_seed=s,
                             plan_cost=out["cost"], seconds=sec, n_ldv=cls.count(0), n_mdv=cls.count(1),
                             **{k: ev[k] for k in KEEP}))
    pickle.dump(rows, open(cache, "wb"))
    return rows


if __name__ == "__main__":
    from lgaco import config as C
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
    tasks = [(d, p, n, s) for s in range(N_INST) for n in SIZES for (d, p) in C.TEST_SCENARIOS]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(work)(*t) for t in tasks)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(os.path.join(OUT, "lg_forecast.csv"), index=False)
    print("runs:", len(df), "| done in", round(time.time() - t0), "s", flush=True)

    # reproduction check against the main benchmark
    ref = pd.read_csv(os.path.join(C.RESULTS_DIR, "benchmark.csv"))
    ref = ref[ref.method == "LG-ACO"][["inst", "aco_seed", "cost", "plan_cost"]]
    new = df[df.method == "LG-ACO"][["inst", "aco_seed", "cost", "plan_cost"]]
    m = new.merge(ref, on=["inst", "aco_seed"], suffixes=("_new", "_ref"))
    dmax = float(np.max(np.abs(m.cost_new - m.cost_ref))) if len(m) else float("nan")
    pmax = float(np.max(np.abs(m.plan_cost_new - m.plan_cost_ref))) if len(m) else float("nan")
    print(f"reproduction of LG-ACO: {len(m)} of {len(new)} runs matched; max |diff| realised {dmax:.2e}, planned {pmax:.2e}")
