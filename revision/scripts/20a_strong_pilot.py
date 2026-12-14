"""Validation pilot of the stronger-baseline experiment, version 2 (validation instances only).

Every timed worker is pinned to its own efficiency core (strongbl.common.pinned_map); the
i7-1250U is a hybrid CPU and unpinned CPU time depends on the core type (pilot v1 defect).

Phase 1  colony runs (TD-ACO, TD-ACO-CA, LG-ACO; 3 seeds) and Greedy NN on the 21 validation
         instances, each followed by TD-LS with K = 10 and K = 20  ->  K rule, O2 rule, runtimes.
Phase 2  PAIRED PyVRP budget calibration.  On each validation instance, in one pinned process:
         LG-ACO (seed 0) + TD-LS, PyVRP (mean17, margin 0, seed 0) at 1,000 and 8,000 iterations,
         twice, in alternating order.  PyVRP CPU (build + solve) = a + b * iterations;
         instance iterations = (LG-ACO + TD-LS CPU - a) / b; per size the median, rounded to 100.
         The fixed start-up cost a (model building, initial solution) is thereby included.
Phase 3  grid: aggregation x starting margin, budget-matched iterations, seed 0; exact TD evaluation
         of every PyVRP plan; TD-LS on the feasible ones.
         Rules (fixed in advance):
           margin*(agg) = smallest margin with >= 95 % TD-feasible plans at first solve;
           on an infeasible plan the margin is escalated through MARGINS (as on the test set);
           aggregation  = smallest mean of (PyVRP + TD-LS planning cost) / (greedy planning cost).
Phase 3b/3c  PyVRP seeds 1-2 and budgets x0.5 / x2 of the selected configuration (reported only).
Phase 3d PAIRED budget verification: on each validation instance, in one pinned process,
         LG-ACO + TD-LS, then PyVRP at the budget-matched iterations for every aggregation (at its
         starting margin), then LG-ACO + TD-LS again.  Per size and aggregation the median of the
         instance ratios PyVRP CPU / LG-ACO + TD-LS CPU must lie within 1 +- PV_BUDGET_TOLERANCE;
         otherwise the configuration is marked as failed and the test script refuses to run.
Phase 4  determinism of the selected PyVRP configuration (two identical solves, 3 instances).
Phase 5  timing repeatability: LG-ACO + TD-LS and PyVRP re-timed 3 times sequentially (1 pinned worker).

Writes results_strongbl/pilot_*.csv, frozen_config.json, env.json and pilot_summary.txt.
No test instance is touched.  Pilot v1 outputs: results_strongbl/pilot_v1_superseded/.

usage: python scripts/20a_strong_pilot.py [n_jobs]
"""
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strongbl.common import OUT_DIR, pinned_map  # noqa: E402

CACHE = os.path.join(OUT_DIR, "pilot_cache")
VAL_ISEED = 200          # instance seed of the validation instances (names ..._s200)


def _cached(name, fn, *args):
    path = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    out = fn(*args)
    pickle.dump(out, open(path, "wb"))
    return out


def _pool():
    from lgaco import config as C
    return pickle.load(open(os.path.join(C.CACHE_DIR, "val_pool.pkl"), "rb"))


def _policy():
    from lgaco import config as C
    from lgaco.policy import load_policy
    policy, _ = load_policy(os.path.join(C.CACHE_DIR, "policy_gnn_s0.pt"))
    z = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))["z"]
    return policy, z


def _lg_planner(inst, ten, method, policy, z):
    from lgaco import config as C
    from lgaco.aco import Planner
    from lgaco.policy import residual_for
    pl = Planner(inst, ten, class_aware=method == "TD-ACO-CA")
    t_inf, c_inf = 0.0, 0.0
    if method == "LG-ACO":
        t0, c0 = time.perf_counter(), time.process_time()
        pl.set_residual(tuple(C.LG_STRENGTH * x for x in residual_for(policy, pl, z)))
        t_inf, c_inf = time.perf_counter() - t0, time.process_time() - c0
    return pl, t_inf, c_inf


def _lg_ls(inst, ten, policy, z, K, s=0):
    """LG-ACO (colony seed s) + TD-LS; returns wall and CPU seconds (inference + colony + TD-LS)."""
    from strongbl.common import colony_seed
    from strongbl.tdls import LocalSearch
    pl, t_inf, c_inf = _lg_planner(inst, ten, "LG-ACO", policy, z)
    t0, c0 = time.perf_counter(), time.process_time()
    out = pl.run(seed=colony_seed(VAL_ISEED, s))
    t_col, c_col = time.perf_counter() - t0, time.process_time() - c0
    _, st = LocalSearch(inst, ten, K=K).run(out["routes"])
    return dict(wall=t_inf + t_col + st["ls_seconds"], cpu=c_inf + c_col + st["ls_cpu"], colony_wall=t_col,
                colony_cpu=c_col, ls_wall=st["ls_seconds"], ls_cpu=st["ls_cpu"])


# ---------------------------------------------------------------------------------------------- phase 1
def phase1(k):
    from strongbl.common import colony_seed, single_thread
    single_thread()
    from strongbl.config_strong import COLONY_SEEDS, K_CANDIDATES
    from strongbl.tdeval import Evaluator
    from strongbl.tdls import LocalSearch
    inst, ten = _pool()[k]
    policy, z = _policy()
    ev = Evaluator(inst, ten)
    rows = []
    plans = {}

    def ls_rows(base, routes):
        plans[(base["method"], base["seed"], "before")] = routes
        for K in K_CANDIDATES:
            out, st = LocalSearch(inst, ten, K=K).run(routes)
            p = ev.plan(out)
            plans[(base["method"], base["seed"], f"after_K{K}")] = out
            rows.append(dict(base, K=K, plan_after=p["cost"], nveh_after=p["nveh"], feasible_after=p["feasible"],
                             **{kk: v for kk, v in st.items() if kk not in ("plan_before", "plan_after")}))

    from lgaco.aco import Planner
    pl = Planner(inst, ten)
    t0, c0 = time.perf_counter(), time.process_time()
    routes, c = pl.greedy()
    base = dict(inst=inst.name, n=inst.n, method="Greedy NN", seed=0, plan_before=c, nveh_before=len(routes),
                greedy=c, t_infer=0.0, c_infer=0.0, t_search=time.perf_counter() - t0, c_search=time.process_time() - c0,
                core=os.environ.get("STRONGBL_CORE"))
    ls_rows(base, routes)
    for method in ("TD-ACO", "TD-ACO-CA", "LG-ACO"):
        for s in COLONY_SEEDS:
            pl, t_inf, c_inf = _lg_planner(inst, ten, method, policy, z)
            t0, c0 = time.perf_counter(), time.process_time()
            out = pl.run(seed=colony_seed(VAL_ISEED, s))
            base = dict(inst=inst.name, n=inst.n, method=method, seed=s, plan_before=out["cost"],
                        nveh_before=len(out["routes"]), greedy=c, t_infer=t_inf, c_infer=c_inf,
                        t_search=time.perf_counter() - t0, c_search=time.process_time() - c0,
                        core=os.environ.get("STRONGBL_CORE"))
            ls_rows(base, out["routes"])
    return rows, plans


# ---------------------------------------------------------------------------------------------- phase 2
def phase2(k, K):
    """Paired calibration on one instance (see module docstring)."""
    from strongbl.common import single_thread
    single_thread()
    from strongbl.config_strong import CALIB_REPS, PV_CALIB_ITERS
    from strongbl.pyvrp_model import solve
    inst, ten = _pool()[k]
    policy, z = _policy()
    lg, pv = [], {it: [] for it in PV_CALIB_ITERS}
    for rep in range(CALIB_REPS):
        order = ["lg"] + list(PV_CALIB_ITERS)
        if rep % 2:
            order = order[::-1]
        for job in order:
            if job == "lg":
                lg.append(_lg_ls(inst, ten, policy, z, K))
            else:
                _, info = solve(inst, ten, "mean17", 0.0, job, 0)
                pv[job].append(dict(cpu=info["pv_total_cpu"], wall=info["pv_build_s"] + info["pv_solve_s"]))
    i0, i1 = PV_CALIB_ITERS
    row = dict(inst=inst.name, n=inst.n, core=os.environ.get("STRONGBL_CORE"),
               lg_cpu=float(np.mean([x["cpu"] for x in lg])), lg_wall=float(np.mean([x["wall"] for x in lg])),
               lg_cpu_reps=[x["cpu"] for x in lg],
               cpu0=float(np.mean([x["cpu"] for x in pv[i0]])), cpu1=float(np.mean([x["cpu"] for x in pv[i1]])),
               wall0=float(np.mean([x["wall"] for x in pv[i0]])), wall1=float(np.mean([x["wall"] for x in pv[i1]])),
               iters0=i0, iters1=i1)
    row["b"] = (row["cpu1"] - row["cpu0"]) / (i1 - i0)
    row["a"] = row["cpu0"] - row["b"] * i0
    row["iters_match"] = (row["lg_cpu"] - row["a"]) / row["b"]
    row["wall_over_cpu"] = (row["lg_wall"] + row["wall0"] + row["wall1"]) / (row["lg_cpu"] + row["cpu0"] + row["cpu1"])
    return row


# ---------------------------------------------------------------------------------------------- phase 3
def phase3(k, agg, iters, K, margins=None, seed=0, tag=""):
    """PyVRP solves for the given margins (default: all candidate margins); TD-LS on TD-feasible plans."""
    from strongbl.common import single_thread
    single_thread()
    from strongbl.config_strong import MARGINS
    from strongbl.pyvrp_model import solve
    from strongbl.tdeval import Evaluator
    from strongbl.tdls import LocalSearch
    inst, ten = _pool()[k]
    ev = Evaluator(inst, ten)
    rows, plans = [], {}
    for mg in (MARGINS if margins is None else margins):
        routes, info = solve(inst, ten, agg, mg, iters, seed)
        p = ev.plan(routes)
        row = dict(inst=inst.name, n=inst.n, agg=agg, margin=mg, iters=iters, seed=seed, tag=tag,
                   core=os.environ.get("STRONGBL_CORE"), **info,
                   td_plan=p["cost"], td_feasible=p["feasible"], td_maxdur=p["maxdur"], nveh=p["nveh"],
                   served_once=p["served_once"])
        plans[(agg, mg, iters, seed, "before")] = routes
        if p["feasible"]:
            out, st = LocalSearch(inst, ten, K=K).run(routes)
            plans[(agg, mg, iters, seed, "after")] = out
            row.update(ls_plan=st["plan_after"], ls_seconds=st["ls_seconds"], ls_cpu=st["ls_cpu"],
                       ls_moves=st["ls_moves"], nveh_ls=len(out))
        rows.append(row)
    return rows, plans


def phase3_escalate(k, agg, margin0, iters, K, seed, tag):
    """The test-set protocol on one validation instance: escalate the margin until the plan is TD-feasible."""
    from strongbl.config_strong import MARGINS
    rows, plans = [], {}
    for mg in [m for m in MARGINS if m >= margin0]:
        r, p = phase3(k, agg, iters, K, margins=[mg], seed=seed, tag=tag)
        rows += r
        plans.update(p)
        if r[0]["td_feasible"]:
            break
    return rows, plans


# ---------------------------------------------------------------------------------------------- phase 3d
def phase3d(k, K, iters, agg_margins):
    """Paired budget verification on one instance: LG-ACO + TD-LS, PyVRP for every aggregation, LG-ACO + TD-LS."""
    from strongbl.common import single_thread
    single_thread()
    from strongbl.pyvrp_model import solve
    inst, ten = _pool()[k]
    policy, z = _policy()
    a = _lg_ls(inst, ten, policy, z, K)
    pv = {}
    for agg, mg in agg_margins.items():
        _, info = solve(inst, ten, agg, mg, iters, 0)
        pv[agg] = info
    b = _lg_ls(inst, ten, policy, z, K)
    rows = []
    for agg, info in pv.items():
        lg_cpu, lg_wall = (a["cpu"] + b["cpu"]) / 2, (a["wall"] + b["wall"]) / 2
        pv_wall = info["pv_build_s"] + info["pv_solve_s"]
        rows.append(dict(inst=inst.name, n=inst.n, core=os.environ.get("STRONGBL_CORE"), agg=agg,
                         margin=agg_margins[agg], iters=iters, lg_cpu=lg_cpu, lg_wall=lg_wall,
                         lg_cpu_first=a["cpu"], lg_cpu_second=b["cpu"], lg_ls_cpu=(a["ls_cpu"] + b["ls_cpu"]) / 2,
                         pv_cpu=info["pv_total_cpu"], pv_wall=pv_wall, pv_build_s=info["pv_build_s"],
                         ratio_cpu=info["pv_total_cpu"] / lg_cpu, ratio_wall=pv_wall / lg_wall))
    return rows


# ---------------------------------------------------------------------------------------------- phase 4
def phase4(k, agg, margin, iters):
    from strongbl.common import single_thread
    single_thread()
    from strongbl.pyvrp_model import solve
    inst, ten = _pool()[k]
    a, ia = solve(inst, ten, agg, margin, iters, 0)
    b, ib = solve(inst, ten, agg, margin, iters, 0)
    return dict(inst=inst.name, n=inst.n, identical=a == b, cost_a=ia["pv_cost"], cost_b=ib["pv_cost"],
                t_a=ia["pv_solve_s"], t_b=ib["pv_solve_s"])


# ---------------------------------------------------------------------------------------------- phase 5
def phase5(k, agg, margin, iters, K, rep):
    from strongbl.common import single_thread
    single_thread()
    from strongbl.pyvrp_model import solve
    inst, ten = _pool()[k]
    policy, z = _policy()
    lg = _lg_ls(inst, ten, policy, z, K)
    _, info = solve(inst, ten, agg, margin, iters, 0)
    return dict(inst=inst.name, n=inst.n, rep=rep, lg_total_s=lg["wall"], lg_total_cpu=lg["cpu"],
                lg_colony_s=lg["colony_wall"], lg_ls_s=lg["ls_wall"],
                pv_solve_s=info["pv_build_s"] + info["pv_solve_s"], pv_solve_cpu=info["pv_total_cpu"])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


if __name__ == "__main__":
    from lgaco import config as C
    from strongbl import config_strong as S
    from strongbl.common import env_info, pin_self
    os.makedirs(CACHE, exist_ok=True)
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    pool = _pool()
    ks = list(range(len(pool)))
    sizes = {k: pool[k][0].n for k in ks}
    assert all(inst.day in (0, 1, 2) for inst, _ in pool), "validation instances must come from development days"
    log = []

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.append(msg)

    t_all = time.time()
    say("pilot version 2; workers pinned to cores", list(__import__("strongbl.common", fromlist=["WORKER_CORES"]).WORKER_CORES[:n_jobs]))
    # ---------------- phase 1
    t0 = time.time()
    res = pinned_map(_cached, [(f"p1p_{k}", phase1, k) for k in ks], n_jobs)
    p1 = pd.DataFrame([r for rows, _ in res for r in rows])
    all_plans = {}
    for k, (_, pl_) in zip(ks, res):
        for key, routes in pl_.items():
            all_plans[(pool[k][0].name, "colony") + key] = routes
    p1.to_csv(os.path.join(OUT_DIR, "pilot_runs.csv"), index=False)
    say(f"phase 1 done in {time.time() - t0:.0f} s; rows {len(p1)}; all LS results feasible: {bool(p1.feasible_after.all())}")
    w = p1.pivot_table(index=["inst", "method", "seed"], columns="K", values="plan_after")
    rel = 100 * (w[20] / w[10] - 1)
    k_change = float(rel.mean())
    K = 10 if abs(k_change) < S.K_RULE_THRESHOLD else 20
    say(f"K rule: mean change of the LS cost from K=10 to K=20 = {k_change:+.4f} % (|.| < {S.K_RULE_THRESHOLD} -> K=10) -> K = {K}")
    lg = p1[(p1.method == "LG-ACO") & (p1.K == K)].copy()
    lg["total_s"] = lg.t_infer + lg.t_search + lg.ls_seconds
    lg["total_cpu"] = lg.c_infer + lg.c_search + lg.ls_cpu
    say("phase-1 median LG-ACO + TD-LS per size: wall s", lg.groupby("n").total_s.median().round(2).to_dict(),
        "CPU s", lg.groupby("n").total_cpu.median().round(2).to_dict())
    ls_n100 = float(p1[(p1.n == 100) & (p1.K == K) & (p1.method != "Greedy NN")].ls_seconds.median())
    run_o2 = ls_n100 < S.O2_MAX_LS_SECONDS_N100
    say(f"median TD-LS call at n=100: {ls_n100:.2f} s -> optional arm O2 {'runs' if run_o2 else 'is not run'}"
        f" (threshold {S.O2_MAX_LS_SECONDS_N100} s)")
    # ---------------- phase 2: paired calibration
    t0 = time.time()
    p2 = pd.DataFrame(pinned_map(_cached, [(f"p2p_{k}_{K}", phase2, k, K) for k in ks], n_jobs))
    p2.to_csv(os.path.join(OUT_DIR, "pilot_pyvrp_speed.csv"), index=False)
    g2 = p2.groupby("n")
    iters = {int(n): int(max(S.PV_MIN_ITERS, round(float(v), -2))) for n, v in g2.iters_match.median().items()}
    target = g2.lg_cpu.median().to_dict()
    say(f"phase 2 (paired calibration) done in {time.time() - t0:.0f} s; median LG-ACO + TD-LS CPU s",
        {int(n): round(v, 2) for n, v in target.items()}, "; PyVRP fixed a (s)",
        {int(n): round(v, 3) for n, v in g2.a.median().items()}, "per iteration b (ms)",
        {int(n): round(1000 * v, 4) for n, v in g2.b.median().items()}, "; median wall/CPU",
        round(float(p2.wall_over_cpu.median()), 3), "-> budget-matched iterations:", iters)
    # ---------------- phase 3
    t0 = time.time()
    tasks3 = [(k, agg) for k in ks for agg in S.AGG_CANDIDATES]
    res = pinned_map(_cached, [(f"p3p_{k}_{agg}_{iters[sizes[k]]}_{K}", phase3, k, agg, iters[sizes[k]], K)
                               for k, agg in tasks3], n_jobs)
    p3 = pd.DataFrame([r for rows, _ in res for r in rows])
    for (k, _), (_, pl_) in zip(tasks3, res):
        for key, routes in pl_.items():
            all_plans[(pool[k][0].name, "pyvrp_grid") + key] = routes
    p3.to_csv(os.path.join(OUT_DIR, "pilot_grid.csv"), index=False)
    say(f"phase 3 done in {time.time() - t0:.0f} s; PyVRP solves {len(p3)}; PyVRP-feasible {int(p3.pv_feasible.sum())}")
    greedy = p1[(p1.method == "Greedy NN") & (p1.K == K)].set_index("inst").plan_before
    sel = {}
    for agg in S.AGG_CANDIDATES:
        g = p3[p3["agg"] == agg]
        share = g.groupby("margin").td_feasible.mean()
        ok = [m for m in S.MARGINS if share.get(m, 0.0) >= S.FEASIBLE_SHARE]
        m0 = ok[0] if ok else S.MARGINS[-1]
        finals = []
        for inst_name, gi in g.groupby("inst"):
            gi = gi.set_index("margin")
            chosen = next((m for m in S.MARGINS if m >= m0 and bool(gi.loc[m, "td_feasible"])), None)
            if chosen is None:
                finals.append(dict(inst=inst_name, feasible=False, ratio=np.nan, margin=np.nan))
            else:
                finals.append(dict(inst=inst_name, feasible=True, margin=chosen,
                                   ratio=gi.loc[chosen, "ls_plan"] / greedy[inst_name],
                                   ratio_nols=gi.loc[chosen, "td_plan"] / greedy[inst_name]))
        f = pd.DataFrame(finals)
        sel[agg] = dict(margin0=m0, feasible_share_by_margin={str(m): round(float(v), 3) for m, v in share.items()},
                        final_feasible=int(f.feasible.sum()), mean_ratio_ls=float(f.ratio.mean()),
                        mean_ratio_nols=float(f.ratio_nols.mean()), escalations=int((f.margin > m0).sum()))
        say(f"  {agg}: start margin {m0}; TD-feasible share by margin {sel[agg]['feasible_share_by_margin']};"
            f" final feasible {sel[agg]['final_feasible']}/21; mean (PyVRP+TD-LS)/greedy {sel[agg]['mean_ratio_ls']:.4f};"
            f" without TD-LS {sel[agg]['mean_ratio_nols']:.4f}; escalations {sel[agg]['escalations']}")
    full = [a for a in S.AGG_CANDIDATES if sel[a]["final_feasible"] == len(ks)] or list(S.AGG_CANDIDATES)
    agg_best = min(full, key=lambda a: sel[a]["mean_ratio_ls"])
    margin0 = sel[agg_best]["margin0"]
    say(f"selected aggregation: {agg_best}, starting margin {margin0}")
    # ---------------- phase 3b/3c (reported only; they do not change the selection)
    t0 = time.time()
    tasks = ([(k, iters[sizes[k]], s, "seed") for k in ks for s in S.PYVRP_SEEDS if s != 0]
             + [(k, int(max(S.PV_MIN_ITERS, round(f * iters[sizes[k]], -2))), 0, f"budget_x{f}")
                for k in ks for f in (0.5, 2.0)])
    res = pinned_map(_cached, [(f"p3xp_{k}_{agg_best}_{margin0}_{it}_{s}_{K}", phase3_escalate, k, agg_best, margin0,
                                it, K, s, tag) for k, it, s, tag in tasks], n_jobs)
    p3x = pd.DataFrame([r for rows, _ in res for r in rows])
    for (k, *_), (_, pl_) in zip(tasks, res):
        for key, routes in pl_.items():
            all_plans[(pool[k][0].name, "pyvrp_extra") + key] = routes
    p3x.to_csv(os.path.join(OUT_DIR, "pilot_pyvrp_extra.csv"), index=False)
    pickle.dump(all_plans, open(os.path.join(OUT_DIR, "pilot_plans.pkl"), "wb"))
    say(f"phase 3b/3c (PyVRP seeds 1-2, budgets x0.5 and x2) done in {time.time() - t0:.0f} s; solves {len(p3x)}")
    # ---------------- phase 3d: paired budget verification, every aggregation at its starting margin
    t0 = time.time()
    agg_margins = {a: sel[a]["margin0"] for a in S.AGG_CANDIDATES}
    res = pinned_map(_cached, [(f"p3d_{k}_{iters[sizes[k]]}_{K}", phase3d, k, K, iters[sizes[k]], agg_margins)
                               for k in ks], n_jobs)
    p3d = pd.DataFrame([r for rows in res for r in rows])
    p3d.to_csv(os.path.join(OUT_DIR, "pilot_budget_check.csv"), index=False)
    chk = p3d.groupby(["n", "agg"]).agg(ratio_cpu=("ratio_cpu", "median"), ratio_wall=("ratio_wall", "median"),
                                        lg_cpu=("lg_cpu", "median"), pv_cpu=("pv_cpu", "median"))
    budget_check = {f"{int(n)}_{a}": {kk: float(v) for kk, v in r.items()} for (n, a), r in chk.iterrows()}
    budget_ok = bool((abs(chk.ratio_cpu - 1) <= S.PV_BUDGET_TOLERANCE).all())
    say(f"phase 3d (paired budget verification) done in {time.time() - t0:.0f} s; median PyVRP CPU / LG-ACO + TD-LS CPU:",
        {k: round(v["ratio_cpu"], 3) for k, v in budget_check.items()},
        "-> all within tolerance" if budget_ok else f"-> OUTSIDE 1 +- {S.PV_BUDGET_TOLERANCE}: configuration NOT valid")
    # ---------------- phase 4
    det_k = [ks[i] for i in (0, 1, 2)]           # one instance per size
    p4 = pd.DataFrame(pinned_map(phase4, [(k, agg_best, margin0, iters[sizes[k]]) for k in det_k], n_jobs))
    p4.to_csv(os.path.join(OUT_DIR, "pilot_determinism.csv"), index=False)
    say("phase 4 determinism (identical routes and cost on repeat):", bool(p4.identical.all()))
    # ---------------- phase 5 (sequential, one pinned worker = this process)
    t0 = time.time()
    pin_self()
    p5 = pd.DataFrame([phase5(k, agg_best, margin0, iters[sizes[k]], K, rep) for rep in range(3) for k in det_k])
    p5.to_csv(os.path.join(OUT_DIR, "pilot_timing_repeat.csv"), index=False)
    say(f"phase 5 done in {time.time() - t0:.0f} s")
    # ---------------- freeze
    frozen = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), pilot_version=2,
        source="validation instances only (cache/val_pool.pkl, 21 instances)",
        K=K, k_rule_mean_change_pct=k_change, ls_operators=list(__import__("strongbl.tdls", fromlist=["OPERATORS"]).OPERATORS),
        aggregation=agg_best, margin0=margin0, margins=list(S.MARGINS), pyvrp_iters=iters,
        pyvrp_long_iters={n: v * S.PV_LONG_FACTOR for n, v in iters.items()}, pyvrp_params="package defaults",
        budget_rule="paired, pinned CPU (process_time) calibration: per instance iterations = "
                    "(LG-ACO + TD-LS CPU - a) / b with PyVRP CPU = a + b * iterations; per size the median",
        budget_target_cpu_seconds={int(a): float(b) for a, b in target.items()},
        budget_target_wall_seconds={int(a): float(b) for a, b in g2.lg_wall.median().items()},
        pyvrp_cpu_fixed_s={int(a): float(b) for a, b in g2.a.median().items()},
        pyvrp_s_per_iter={int(a): float(b) for a, b in g2.b.median().items()},
        budget_check=budget_check, budget_ok=budget_ok, budget_tolerance=S.PV_BUDGET_TOLERANCE,
        worker_cores=list(__import__("strongbl.common", fromlist=["WORKER_CORES"]).WORKER_CORES[:n_jobs]),
        run_o2=bool(run_o2), ls_n100_median_s=ls_n100, colony_seeds=list(S.COLONY_SEEDS), pyvrp_seeds=list(S.PYVRP_SEEDS),
        lg_strength=C.LG_STRENGTH, policy_file="cache/policy_gnn_s0.pt",
        policy_sha256=sha256(os.path.join(C.CACHE_DIR, "policy_gnn_s0.pt")),
        windows_sha256=sha256(os.path.join(C.CACHE_DIR, "windows.npz")),
        selection=sel)
    json.dump(frozen, open(os.path.join(OUT_DIR, "frozen_config.json"), "w"), indent=2)
    json.dump(env_info(), open(os.path.join(OUT_DIR, "env.json"), "w"), indent=2)
    say(f"pilot finished in {time.time() - t_all:.0f} s; frozen_config.json written (budget_ok = {budget_ok})")
    open(os.path.join(OUT_DIR, "pilot_summary.txt"), "w").write("\n".join(log) + "\n")
