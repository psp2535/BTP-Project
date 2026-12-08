"""Parameter study of the ACO engine on development-day instances (Feb 3-4).

Only the planning cost of the optimiser is compared; no test-day data is used.
Writes results/tune_aco.csv."""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def work(day, period, n, seed, configs):
    from lgaco.aco import Planner
    from lgaco.forecast import realized_window
    from lgaco.instance import build_tensors, make_instance
    from lgaco.network import load_network
    net = load_network()
    inst = make_instance(net, day, period, n, D=4, seed=seed)
    ten = build_tensors(net, inst, realized_window(net, inst.issue_hour))
    rows = []
    planners = {}
    for cid, cfg in configs:
        beta = cfg["beta"]
        if beta not in planners:
            planners[beta] = Planner(inst, ten, beta=beta)
        pl = planners[beta]
        g = pl.reference_cost()
        kw = {k: v for k, v in cfg.items() if k != "beta"}
        out = pl.run(n_iters=100, n_ants=20, seed=seed, **kw)
        h = out["hist_best"]
        rows.append(dict(cid=cid, inst=inst.name, n=n, greedy=g, c10=h[9], c25=h[24], c50=h[49], c100=h[-1], **cfg))
    return rows


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "a"
    configs = []
    if stage == "a":      # visibility weight x greediness x trail update
        for beta, q0 in itertools.product([2.0, 4.0, 6.0, 8.0], [0.0, 0.5, 0.9]):
            configs.append(dict(beta=beta, q0=q0, alpha=0.0))
            configs.append(dict(beta=beta, q0=q0, update="mmas", rho=0.1, tau_min=0.05, bsf_every=3))
            configs.append(dict(beta=beta, q0=q0, update="mmas", rho=0.2, tau_min=0.02, bsf_every=1))
            configs.append(dict(beta=beta, q0=q0, update="acs", rho=0.1, xi=0.1, deposit=2.0))
    elif stage == "b":    # refinement around the best stage-a region (edit after reading stage a)
        for beta, q0, rho, tmin, be in itertools.product([4.0, 6.0], [0.5, 0.75, 0.9], [0.05, 0.1, 0.2], [0.02, 0.1], [1, 3]):
            configs.append(dict(beta=beta, q0=q0, update="mmas", rho=rho, tau_min=tmin, bsf_every=be))
    configs = list(enumerate(configs))
    tasks = [(1, "morning", 50, 0), (1, "evening", 50, 1), (2, "midday", 50, 2), (2, "morning", 100, 3), (1, "midday", 100, 4)]
    jobs = []
    for t in tasks:                       # large instances are split over two workers
        parts = [configs[0::2], configs[1::2]] if t[2] >= 100 else [configs]
        jobs += [(t, part) for part in parts]
    res = Parallel(n_jobs=6)(delayed(work)(*t, part) for t, part in jobs)
    df = pd.DataFrame([r for rr in res for r in rr])
    from lgaco import config as C
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(C.RESULTS_DIR, f"tune_aco_{stage}.csv"), index=False)
    for c in ("c10", "c25", "c50", "c100"):
        df[c + "_rel"] = df[c] / df["greedy"]
    keys = [k for k in ["beta", "q0", "alpha", "update", "rho", "tau_min", "bsf_every", "deposit"] if k in df.columns]
    summ = df.groupby(["cid"] + keys, dropna=False)[["c10_rel", "c25_rel", "c50_rel", "c100_rel"]].mean().reset_index()
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(summ.sort_values("c100_rel").round(4).to_string())
