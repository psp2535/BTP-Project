"""Operating scenarios on the test days.

A  tight shift    T_max = 5 h instead of 8 h: the duration limit binds, so errors in the
                  planning speeds can turn into routes that run over the shift when executed.
B  fuel weight    the same instances planned with fuel price 0 (time and fixed cost only),
                  1.4 (base case) and 2.8 GBP/L; shows how much the fuel term changes the plan.
C  budget         TD-ACO, TD-ACO-CA and LG-ACO with 500 instead of 100 iterations (first
                  instance seed): realised cost after 100, 200, 300 and 500 iterations.

All plans are executed under the realised speeds.  One colony seed per instance.
usage: python 08_scenarios.py [n_jobs] [instance seeds]
Output: results/scenarios.csv
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TIGHT_H = 5.0
A_METHODS = {"Classical ACO": ("static", False), "TD-ACO (profile)": ("profile", False), "TD-ACO": ("tcfmu", False),
             "LG-ACO": ("tcfmu", True), "TD-ACO (oracle)": ("oracle", False)}
FUEL_PRICES = (0.0, 1.4, 2.8)
LONG_ITERS, LONG_CHECK = 500, (100, 200, 300, 500)


def work(day, period, n, iseed):
    from lgaco import config as C
    os.makedirs(os.path.join(C.RESULTS_DIR, "scen"), exist_ok=True)
    cache = os.path.join(C.RESULTS_DIR, "scen", f"d{day}_{period}_n{n}_s{iseed}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import torch
    torch.set_num_threads(1)
    from lgaco.aco import Planner, evaluate
    from lgaco.instance import build_tensors, make_instance
    from lgaco.network import load_network
    from lgaco.policy import load_policy, residual_for

    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))["z"]
    pol, _ = load_policy(os.path.join(C.CACHE_DIR, "policy_gnn_s0.pt"))
    key = f"{day}_{period}"
    ve_real = net.edge_speed(W["oracle_" + key]).tolist()
    inst = make_instance(net, day, period, n, D=4, seed=iseed)
    tens = {info: build_tensors(net, inst, W[f"{info}_{key}"], time_dependent=info != "static")
            for info in ("static", "profile", "tcfmu", "oracle")}
    rows = []
    keep = ("fuel", "dur", "dist", "fixed", "nveh", "n_late", "overtime", "maxdur", "served", "co2")

    def add(scenario, method, ev, plan, extra=None):
        rows.append(dict(inst=inst.name, day=day, period=period, n=n, iseed=iseed, scenario=scenario, method=method,
                         plan_cost=plan, cost=ev["cost"], **{k: ev[k] for k in keep}, **(extra or {})))

    # ---- B: fuel weight (8 h shift, TCFMu forecast, hand-crafted visibility)
    for cf in FUEL_PRICES:
        pl = Planner(inst, tens["tcfmu"], c_fuel=cf)
        out = pl.run(seed=1000 * iseed)
        ev = evaluate(net, inst, tens["tcfmu"], out["routes"], ve_real)
        add("fuel", f"c_f={cf:g}", ev, out["cost"], dict(c_fuel=cf))

    # ---- C: five-fold budget (first instance seed only): does the hand-crafted colony catch up?
    if iseed == 0:
        for method, (learned, ca) in {"TD-ACO": (False, False), "TD-ACO-CA": (False, True), "LG-ACO": (True, False)}.items():
            pl = Planner(inst, tens["tcfmu"], class_aware=ca)
            if learned:
                pl.set_residual(tuple(C.LG_STRENGTH * x for x in residual_for(pol, pl, emb)))
            out = pl.run(seed=1000 * iseed, n_iters=LONG_ITERS, checkpoints=LONG_CHECK)
            for k in LONG_CHECK:
                ev = evaluate(net, inst, tens["tcfmu"], out["snaps"][k], ve_real)
                add("budget", method, ev, float(out["hist_best"][k - 1]), dict(iters=k, seconds=float(out["hist_time"][k - 1])))

    # ---- A: tight shift
    C.T_MAX_S = TIGHT_H * 3600.0
    for method, (info, learned) in A_METHODS.items():
        pl = Planner(inst, tens[info])
        if learned:
            pl.set_residual(tuple(C.LG_STRENGTH * x for x in residual_for(pol, pl, emb)))
        out = pl.run(seed=1000 * iseed)
        ev = evaluate(net, inst, tens[info], out["routes"], ve_real)
        add("tight", method, ev, out["cost"])
    C.T_MAX_S = 8 * 3600.0
    pickle.dump(rows, open(cache, "wb"))
    return rows


if __name__ == "__main__":
    from lgaco import config as C
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    tasks = [(d, p, n, s) for s in range(n_inst) for n in (50, 100) for (d, p) in C.TEST_SCENARIOS]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(work)(*t) for t in tasks)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(os.path.join(C.RESULTS_DIR, "scenarios.csv"), index=False)
    print("done in", round(time.time() - t0), "s")
    print(df.groupby(["scenario", "n", "method"])[["cost", "fuel", "dur", "dist", "nveh", "n_late", "overtime", "served"]].mean().round(2).to_string())
