"""Supplement of 07_multidepot.py: LG-ACO (validation-selected correction strength)
on the same instances with D = 1, 2, 4, 6 depots (the visibility network was
trained with D = 4 only, so D = 1, 2, 6 test its transfer to other depot layouts),
and cluster-first planning with LG-ACO inside every cluster.
Merges everything into results/multidepot.csv.
usage: python 07b_multidepot_lg.py [n_jobs] [instance seeds]"""
import glob
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def work(day, period, n, iseed):
    from lgaco import config as C
    os.makedirs(os.path.join(C.RESULTS_DIR, "mdlg"), exist_ok=True)
    cache = os.path.join(C.RESULTS_DIR, "mdlg", f"d{day}_{period}_n{n}_s{iseed}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import torch
    torch.set_num_threads(1)
    from lgaco.aco import Planner, evaluate
    from lgaco.instance import build_tensors, make_instance, sub_problem, with_depots
    from lgaco.network import load_network
    from lgaco.policy import load_policy, residual_for

    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))["z"]
    pol, _ = load_policy(os.path.join(C.CACHE_DIR, "policy_gnn_s0.pt"))
    key = f"{day}_{period}"
    ve_real = net.edge_speed(W["oracle_" + key]).tolist()
    vff_e = net.edge_speed(W["vff_" + key][:, None])[:, 0]
    base = make_instance(net, day, period, n, D=4, seed=iseed)
    keep = ("cost", "fuel", "dur", "dist", "fixed", "nveh", "n_late", "co2", "served", "maxdur")
    rows = []
    for D in (4, 1, 2, 6):
        inst = base if D == 4 else with_depots(net, base, D)
        ten = build_tensors(net, inst, W["tcfmu_" + key])
        pl = Planner(inst, ten)
        pl.set_residual(tuple(C.LG_STRENGTH * x for x in residual_for(pol, pl, emb)))
        t0 = time.perf_counter()
        out = pl.run(seed=1000 * iseed)
        ev = evaluate(net, inst, ten, out["routes"], ve_real, vff_e)
        rows.append(dict(inst=base.name, day=day, period=period, n=n, iseed=iseed, config="integrated-LG", D=D,
                         plan_cost=out["cost"], seconds=time.perf_counter() - t0, **{k: ev[k] for k in keep}))
        if D == 4:
            # cluster-first with LG-ACO in every cluster: same pre-assignment (cheapest depot) and the same
            # full budget per depot as the cluster-first baseline of 07_multidepot.py
            near = np.argmin(np.stack([pl.leg[0, 0, d, D:] + pl.leg[0, 0, D:, d] for d in range(D)]), axis=0)
            t0 = time.perf_counter()
            tot = {k: 0.0 for k in keep}
            plan = 0.0
            for d in range(D):
                idx = np.nonzero(near == d)[0]
                if len(idx) == 0:
                    continue
                sub, st = sub_problem(inst, ten, d, idx)
                ps = Planner(sub, st)
                if len(idx) >= 6:   # the network's neighbourhood features need at least six customers
                    ps.set_residual(tuple(C.LG_STRENGTH * x for x in residual_for(pol, ps, emb)))
                o = ps.run(seed=1000 * iseed + d)
                e = evaluate(net, sub, st, o["routes"], ve_real, vff_e)
                plan += o["cost"]
                for k in keep:
                    tot[k] = max(tot[k], e[k]) if k == "maxdur" else tot[k] + e[k]
            rows.append(dict(inst=base.name, day=day, period=period, n=n, iseed=iseed, config="cluster-first-LG", D=D,
                             plan_cost=plan, seconds=time.perf_counter() - t0, **tot))
    pickle.dump(rows, open(cache, "wb"))
    return rows


if __name__ == "__main__":
    from lgaco import config as C
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    tasks = [(d, p, n, s) for s in range(n_inst) for n in (50, 100) for (d, p) in C.TEST_SCENARIOS]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(work)(*t) for t in tasks)
    lg = [r for rr in res for r in rr]
    raw = [r for f in sorted(glob.glob(os.path.join(C.RESULTS_DIR, "md", "*.pkl"))) for r in pickle.load(open(f, "rb"))]
    td = [dict(r) for r in raw if not r["config"].endswith("-LG")]   # rows of 07_multidepot.py (hand-crafted visibility)
    # caches written by an earlier version of 07_multidepot.py stored the cross-assignment share of the
    # integrated TD-ACO plan (D = 4) on the row that followed it; move it to the row it describes
    stray = {r["inst"]: r["cross_share"] for r in raw if r["config"].endswith("-LG") and r.get("cross_share") is not None}
    for r in td:
        if r["config"] == "integrated" and r["D"] == 4 and r.get("cross_share") is None and r["inst"] in stray:
            r["cross_share"] = stray[r["inst"]]
    df = pd.DataFrame(td + lg)
    done = set(df[df.config == "integrated"].inst) & set(df[df.config == "integrated-LG"].inst)
    df = df[df.inst.isin(done)]
    df.to_csv(os.path.join(C.RESULTS_DIR, "multidepot.csv"), index=False)
    print(df.groupby(["n", "config", "D"])[["cost", "fuel", "dur", "dist", "nveh", "n_late", "served"]].mean().round(2).to_string())
