"""Run-time and scalability (single process, nothing else running).
Output: results/scalability.csv"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from lgaco import config as C  # noqa: E402
from lgaco.aco import Planner, evaluate  # noqa: E402
from lgaco.instance import build_tensors, make_instance  # noqa: E402
from lgaco.network import load_network  # noqa: E402
from lgaco.policy import load_policy, residual_for  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(1)
    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
    pol, _ = load_policy(os.path.join(C.CACHE_DIR, "policy_gnn_s0.pt"))
    rows = []
    for n in (20, 50, 100, 150, 200):
        for iseed in range(3):
            day, period = 3, "morning"
            key = f"{day}_{period}"
            inst = make_instance(net, day, period, n, D=4, seed=iseed)
            ve_real = net.edge_speed(W["oracle_" + key]).tolist()
            t0 = time.perf_counter()
            ten = build_tensors(net, inst, W["tcfmu_" + key])
            t_ten = time.perf_counter() - t0
            pl = Planner(inst, ten)
            t0 = time.perf_counter()
            routes, cg = pl.greedy()
            t_greedy = time.perf_counter() - t0
            eg = evaluate(net, inst, ten, routes, ve_real)
            out = pl.run(seed=iseed)
            e_td = evaluate(net, inst, ten, out["routes"], ve_real)
            t_td = out["hist_time"][-1]
            t0 = time.perf_counter()
            pl.set_residual(tuple(C.LG_STRENGTH * x for x in residual_for(pol, pl, emb["z"])))
            t_inf = time.perf_counter() - t0
            out2 = pl.run(seed=iseed)
            e_lg = evaluate(net, inst, ten, out2["routes"], ve_real)
            rows.append(dict(n=n, iseed=iseed, vehicles_available=int(inst.g_cnt.sum()), t_tensors=t_ten, t_greedy=t_greedy,
                             t_td_aco=t_td, t_infer=t_inf, t_lg_aco=out2["hist_time"][-1], greedy=eg["cost"],
                             td_aco=e_td["cost"], lg_aco=e_lg["cost"], veh_td=e_td["nveh"], veh_lg=e_lg["nveh"],
                             served_td=e_td["served"], served_lg=e_lg["served"]))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "scalability.csv"), index=False)
    print(df.groupby("n").mean().round(3).to_string())
