"""Fleet-level multi-depot experiment on the test days.

For the same customers and demands we compare
  integrated    one colony decides vehicle-depot assignment, customer allocation
                and sequencing jointly (the proposed fleet-level formulation);
  cluster-first every customer is pre-assigned to its cheapest depot and each
                depot is planned separately with the full ant/iteration budget
                (per-depot fleet limits are lifted so that it is always feasible);
  D = 1, 2, 6   integrated planning with a different number of depots.
Plans use TD-ACO with the TCFMu forecast and are scored under realised speeds;
07b_multidepot_lg.py adds LG-ACO on the same instances and writes the merged csv.
Output: results/multidepot.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def work(day, period, n, iseed):
    import pickle
    from lgaco import config as C
    os.makedirs(os.path.join(C.RESULTS_DIR, "md"), exist_ok=True)
    cache = os.path.join(C.RESULTS_DIR, "md", f"d{day}_{period}_n{n}_s{iseed}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    from lgaco.aco import Planner, evaluate
    from lgaco.instance import build_tensors, make_instance, sub_problem, with_depots
    from lgaco.network import load_network

    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    key = f"{day}_{period}"
    ve_real = net.edge_speed(W["oracle_" + key]).tolist()
    vff_e = net.edge_speed(W["vff_" + key][:, None])[:, 0]
    base = make_instance(net, day, period, n, D=4, seed=iseed)
    keep = ("cost", "fuel", "dur", "dist", "fixed", "nveh", "n_late", "co2", "served", "maxdur")
    rows = []

    def add(name, D, ev, plan, sec, extra=None):
        rows.append(dict(inst=base.name, day=day, period=period, n=n, iseed=iseed, config=name, D=D, plan_cost=plan,
                         seconds=sec, **{k: ev[k] for k in keep}, **(extra or {})))

    for D in (4, 1, 2, 6):
        inst = base if D == 4 else with_depots(net, base, D)
        ten = build_tensors(net, inst, W["tcfmu_" + key])
        pl = Planner(inst, ten)
        t0 = time.perf_counter()
        out = pl.run(seed=1000 * iseed)
        ev = evaluate(net, inst, ten, out["routes"], ve_real, vff_e)
        used = np.bincount([inst.g_dep[g] for g, _ in out["routes"]], minlength=D)
        cust_per_dep = np.zeros(D)
        for g, seq in out["routes"]:
            cust_per_dep[inst.g_dep[g]] += len(seq)
        add("integrated", D, ev, out["cost"], time.perf_counter() - t0,
            dict(veh_per_depot="/".join(map(str, used)), cust_per_depot="/".join(str(int(c)) for c in cust_per_dep)))
        if D == 4:
            # share of customers not served from their cheapest depot
            near = np.argmin(np.stack([pl.leg[0, 0, d, D:] + pl.leg[0, 0, D:, d] for d in range(D)]), axis=0)
            cross = sum(int(near[j] != inst.g_dep[g]) for g, seq in out["routes"] for j in seq)
            rows[-1]["cross_share"] = cross / n
            t0 = time.perf_counter()
            tot = {k: 0.0 for k in keep}
            plan = 0.0
            for d in range(D):
                idx = np.nonzero(near == d)[0]
                if len(idx) == 0:
                    continue
                sub, st = sub_problem(inst, ten, d, idx)
                o = Planner(sub, st).run(seed=1000 * iseed + d)
                e = evaluate(net, sub, st, o["routes"], ve_real, vff_e)
                plan += o["cost"]
                for k in keep:
                    tot[k] = max(tot[k], e[k]) if k == "maxdur" else tot[k] + e[k]
            add("cluster-first", D, tot, plan, time.perf_counter() - t0,
                dict(cust_per_depot="/".join(str(int((near == d).sum())) for d in range(D))))
    pickle.dump(rows, open(cache, "wb"))
    return rows


if __name__ == "__main__":
    from lgaco import config as C
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    tasks = [(d, p, n, s) for s in range(n_inst) for n in (50, 100) for (d, p) in C.TEST_SCENARIOS]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(work)(*t) for t in tasks)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(os.path.join(C.RESULTS_DIR, "multidepot.csv"), index=False)
    print(df.groupby(["n", "config", "D"])[["cost", "fuel", "dur", "dist", "nveh", "n_late", "served"]].mean().round(2).to_string())
