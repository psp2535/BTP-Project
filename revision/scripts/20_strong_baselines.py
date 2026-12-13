"""Test run of the stronger-baseline experiment (90 test instances).

Reads ONLY results_strongbl/frozen_config.json (written by the validation pilot,
20a_strong_pilot.py) for every setting; nothing is tuned here.

Arms (per instance):
  Greedy NN                     R0   deterministic
  Greedy NN + TD-LS             M1
  TD-ACO / TD-ACO-CA / LG-ACO   R1-R3  colony seeds 0, 1, 2 (re-runs of results/benchmark.csv)
  ... + TD-LS                   M2-M4
  PyVRP                         R4   static approximation, budget-matched iterations, PyVRP seeds 0, 1, 2
  PyVRP + TD-LS                 M5
  PyVRP long (+ TD-LS)          R5   10 x iterations, seed 0
Every plan is scored by the exact planning evaluator (strongbl.tdeval) under the
TCFMu forecast and executed under the realised speeds by lgaco.aco.evaluate
(the executor of the paper), along the forecast fastest paths.

Timing per row (seconds; wall-clock t_* and CPU c_*): t_tensors (shared by all arms, reported
separately), t_infer (LG-ACO network), t_search (colony or PyVRP incl. model building and
all margin attempts), t_ls (TD-LS); t_total = t_infer + t_search + t_ls.  Every arm of an
instance runs in the same worker process, pinned to one efficiency core (strongbl.common.pinned_map),
so the timings of the arms are paired; the core is recorded per row.

One cache file per instance in results_strongbl/test_cache/; an interrupted run resumes.
Outputs: results_strongbl/strong.csv, strong_routes.pkl.

usage: python scripts/20_strong_baselines.py [n_jobs] [sizes e.g. 20,50,100] [instance seeds e.g. 0,1,2]
"""
import json
import os
import pickle
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strongbl.common import OUT_DIR  # noqa: E402

CACHE = os.path.join(OUT_DIR, "test_cache")
KEEP = ("fuel", "dur", "dist", "fixed", "travel", "ff_time", "dist_cong", "dist_mod", "overtime", "n_late",
        "maxdur", "nveh", "served", "cost", "co2")


def work(day, period, n, iseed, F):
    path = os.path.join(CACHE, f"d{day}_{period}_n{n}_s{iseed}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from strongbl.common import COLONY, Context, colony_seed, single_thread
    single_thread()
    from lgaco.aco import Planner, evaluate
    from strongbl.pyvrp_model import solve
    from strongbl.tdeval import Evaluator
    from strongbl.tdls import LocalSearch

    ctx = Context()
    t0, c0 = time.perf_counter(), time.process_time()
    inst, ten, ve_real, vff_e = ctx.test_instance(day, period, n, iseed)
    t_ten, c_ten = time.perf_counter() - t0, time.process_time() - c0
    ev = Evaluator(inst, ten)
    K = int(F["K"])
    rows, routes_out = [], {}

    def record(method, seed, routes, tm, extra=None):
        p = ev.plan(routes) if routes is not None else None
        row = dict(inst=inst.name, day=day, period=period, n=n, iseed=iseed, method=method, seed=seed,
                   core=os.environ.get("STRONGBL_CORE"), t_tensors=t_ten, c_tensors=c_ten, **tm)
        row["t_total"] = tm.get("t_infer", 0.0) + tm.get("t_search", 0.0) + tm.get("t_ls", 0.0)
        row["c_total"] = tm.get("c_infer", 0.0) + tm.get("c_search", 0.0) + tm.get("c_ls", 0.0)
        if p is not None:
            row.update(plan_cost=p["cost"], plan_feasible=p["feasible"], served_once=p["served_once"],
                       groups_ok=p["groups_ok"], routes_ok=p["routes_ok"], plan_maxdur=p["maxdur"],
                       n_ldv=p["n_ldv"], n_mdv=p["n_mdv"])
            e = evaluate(ctx.net, inst, ten, routes, ve_real, vff_e)
            row.update({k: e[k] for k in KEEP})
            routes_out[(method, seed)] = routes
        else:
            row.update(plan_feasible=False)
        row.update(extra or {})
        rows.append(row)

    def with_ls(method, seed, routes, tm, extra=None):
        t0, c0 = time.perf_counter(), time.process_time()
        out, st = LocalSearch(inst, ten, K=K).run(routes)
        tm2 = dict(tm, t_ls=time.perf_counter() - t0, c_ls=time.process_time() - c0)
        record(method + " + TD-LS", seed, out, tm2,
               dict(extra or {}, ls_moves=st["ls_moves"], ls_evals=st["ls_evals"],
                    **{k: v for k, v in st.items() if k.startswith(("mv_", "gain_"))}))

    # ---- greedy
    pl = Planner(inst, ten)
    t0, c0 = time.perf_counter(), time.process_time()
    routes, c = pl.greedy()
    tm = dict(t_search=time.perf_counter() - t0, c_search=time.process_time() - c0)
    record("Greedy NN", 0, routes, tm, dict(colony_plan_cost=c))
    with_ls("Greedy NN", 0, routes, tm)
    # ---- colonies (exact re-runs of the benchmark)
    for method in COLONY:
        for s in F["colony_seeds"]:
            pl, t_inf, c_inf = ctx.planner(inst, ten, method, with_cpu=True)
            t1, c1 = time.perf_counter(), time.process_time()
            out = pl.run(seed=colony_seed(iseed, s))
            tm = dict(t_infer=t_inf, c_infer=c_inf,
                      t_search=time.perf_counter() - t1, c_search=time.process_time() - c1)
            record(method, s, out["routes"], tm, dict(colony_plan_cost=out["cost"]))
            with_ls(method, s, out["routes"], tm)

    # ---- PyVRP with the margin escalation of the protocol
    def pyvrp_arm(name, seed, iters):
        margins = [m for m in F["margins"] if m >= F["margin0"]]
        t_s = c_s = 0.0
        attempts = 0
        for mg in margins:
            attempts += 1
            routes, info = solve(inst, ten, F["aggregation"], mg, iters, seed)
            t_s += info["pv_build_s"] + info["pv_solve_s"]
            c_s += info["pv_total_cpu"]
            if ev.plan(routes)["feasible"]:
                tm = dict(t_search=t_s, c_search=c_s)
                extra = dict(margin=mg, pv_attempts=attempts, pv_iters=iters, pv_static_cost=info["pv_cost"],
                             pv_feasible_static=info["pv_feasible"])
                record(name, seed, routes, tm, extra)
                with_ls(name, seed, routes, tm, extra)
                return
        tm = dict(t_search=t_s, c_search=c_s)
        record(name, seed, None, tm, dict(margin=None, pv_attempts=attempts, pv_iters=iters))
        record(name + " + TD-LS", seed, None, tm, dict(margin=None, pv_attempts=attempts, pv_iters=iters))

    it = int(F["pyvrp_iters"][str(n)])            # JSON object keys are strings
    it_long = int(F["pyvrp_long_iters"][str(n)])
    for s in F["pyvrp_seeds"]:
        pyvrp_arm("PyVRP", s, it)
    pyvrp_arm("PyVRP long", 0, it_long)

    result = (rows, {(inst.name,) + k: v for k, v in routes_out.items()})
    pickle.dump(result, open(path, "wb"))
    return result


if __name__ == "__main__":
    from lgaco import config as C
    os.makedirs(CACHE, exist_ok=True)
    F = json.load(open(os.path.join(OUT_DIR, "frozen_config.json")))
    if F.get("pilot_version") != 2 or not F.get("budget_ok"):
        sys.exit("frozen_config.json is not a v2 pilot configuration with a passed PyVRP budget check; not running")
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    sizes = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [20, 50, 100]
    iseeds = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    tasks = [(d, p, n, s) for s in iseeds for n in sorted(sizes) for (d, p) in C.TEST_SCENARIOS]
    t0 = time.time()
    from strongbl.common import pinned_map
    res = pinned_map(work, [t + (F,) for t in tasks], n_jobs)
    rows = [r for rr, _ in res for r in rr]
    routes = {k: v for _, rt in res for k, v in rt.items()}
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "strong.csv"), index=False)
    pickle.dump(routes, open(os.path.join(OUT_DIR, "strong_routes.pkl"), "wb"))
    print("done in", round(time.time() - t0), "s;", len(rows), "rows", flush=True)
