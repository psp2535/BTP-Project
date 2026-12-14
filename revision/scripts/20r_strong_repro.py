"""Step 2 of the stronger-baseline experiment: reproduction check.

Re-runs Greedy NN, TD-ACO, TD-ACO-CA and LG-ACO (ACO seed 0) on three test
instances with the conventions of 06_benchmark.py and compares planning and
realised cost with results/benchmark.csv.  Reads results/ only; writes
results_strongbl/repro.csv.

usage: python scripts/20r_strong_repro.py [n_jobs]
"""
import os
import sys
import time

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CASES = [(3, "morning", 20, 0), (4, "midday", 50, 1), (5, "evening", 100, 2)]


def work(day, period, n, iseed):
    from strongbl.common import COLONY, Context, colony_seed, single_thread
    single_thread()
    from lgaco.aco import Planner, evaluate
    ctx = Context()
    inst, ten, ve_real, vff_e = ctx.test_instance(day, period, n, iseed)
    rows = []
    pl = Planner(inst, ten)
    routes, c = pl.greedy()
    ev = evaluate(ctx.net, inst, ten, routes, ve_real, vff_e)
    rows.append(dict(inst=inst.name, method="Greedy NN", plan_cost=c, cost=ev["cost"], seconds=0.0))
    for method in COLONY:
        pl, t_inf = ctx.planner(inst, ten, method)
        t0 = time.perf_counter()
        out = pl.run(seed=colony_seed(iseed, 0), checkpoints=(1, 2, 5, 10, 25, 50, 100))
        sec = time.perf_counter() - t0
        ev = evaluate(ctx.net, inst, ten, out["routes"], ve_real, vff_e)
        rows.append(dict(inst=inst.name, method=method, plan_cost=out["cost"], cost=ev["cost"], seconds=sec + t_inf))
    return rows


if __name__ == "__main__":
    from strongbl.common import OUT_DIR
    from lgaco import config as C
    os.makedirs(OUT_DIR, exist_ok=True)
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    res = Parallel(n_jobs=n_jobs)(delayed(work)(*c) for c in CASES)
    new = pd.DataFrame([r for rows in res for r in rows])
    ref = pd.read_csv(os.path.join(C.RESULTS_DIR, "benchmark.csv"))
    ref = ref[ref.aco_seed == 0][["inst", "method", "plan_cost", "cost", "seconds"]]
    m = new.merge(ref, on=["inst", "method"], suffixes=("_new", "_ref"))
    m["d_plan"] = m.plan_cost_new - m.plan_cost_ref
    m["d_cost"] = m.cost_new - m.cost_ref
    m["exact"] = (m.d_plan.abs() < 1e-9) & (m.d_cost.abs() < 1e-9)
    m.to_csv(os.path.join(OUT_DIR, "repro.csv"), index=False)
    pd.set_option("display.width", 250)
    print(m.to_string())
    print("rows", len(m), "of", len(new), "matched;", int(m.exact.sum()), "exactly reproduced")
