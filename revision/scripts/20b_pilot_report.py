"""Complete report of the validation pilot (validation instances only).

Reads the pilot outputs in results_strongbl/ (pilot_runs.csv, pilot_grid.csv,
pilot_pyvrp_extra.csv, pilot_plans.pkl, pilot_determinism.csv,
pilot_timing_repeat.csv, frozen_config.json, env.json) and the validation
instances (cache/val_pool.pkl).  Every plan is re-scored with the exact planning
evaluator; as a *description only* (never used for any selection) plans are
also executed under the realised speeds of their development day.

Writes results_strongbl/pilot_report.md, pilot_metrics.csv (one row per plan)
and pilot_instances.csv (one row per validation instance).
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.aco import evaluate  # noqa: E402
from lgaco.network import load_network  # noqa: E402
from strongbl.common import OUT_DIR  # noqa: E402
from strongbl.tdeval import Evaluator  # noqa: E402

ARMS = ["Greedy NN", "TD-ACO", "TD-ACO-CA", "LG-ACO", "PyVRP"]


def alloc(inst, routes):
    """Per customer: (depot, class) of the vehicle that serves it."""
    dep = np.full(inst.n, -1)
    cls = np.full(inst.n, -1)
    for g, s in routes:
        dep[s] = inst.g_dep[g]
        cls[s] = inst.g_cls[g]
    return dep, cls


def main():
    F = json.load(open(os.path.join(OUT_DIR, "frozen_config.json")))
    env = json.load(open(os.path.join(OUT_DIR, "env.json")))
    K = int(F["K"])
    agg, m0 = F["aggregation"], F["margin0"]
    pool = pickle.load(open(os.path.join(C.CACHE_DIR, "val_pool.pkl"), "rb"))
    insts = {i.name: (i, t) for i, t in pool}
    assert all(i.day in C.DEV_DAYS for i, _ in pool), "a non-development day entered the pilot"
    plans = pickle.load(open(os.path.join(OUT_DIR, "pilot_plans.pkl"), "rb"))
    p1 = pd.read_csv(os.path.join(OUT_DIR, "pilot_runs.csv"))
    p3 = pd.read_csv(os.path.join(OUT_DIR, "pilot_grid.csv"))
    p3x = pd.read_csv(os.path.join(OUT_DIR, "pilot_pyvrp_extra.csv"))
    p4 = pd.read_csv(os.path.join(OUT_DIR, "pilot_determinism.csv"))
    p5 = pd.read_csv(os.path.join(OUT_DIR, "pilot_timing_repeat.csv"))
    p2 = pd.read_csv(os.path.join(OUT_DIR, "pilot_pyvrp_speed.csv"))
    p3d = pd.read_csv(os.path.join(OUT_DIR, "pilot_budget_check.csv"))
    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    # the cached validation tensors were stored without the predecessor trees that the executor needs;
    # rebuild them from the same cross-fitted development-day forecast and check that they are identical
    from lgaco.instance import build_tensors
    from lgaco.instance import Tensors
    pred_check = []
    for name, (inst, ten) in list(insts.items()):
        if ten.PRED is None:
            t2 = build_tensors(net, inst, W[f"tcfmu_{inst.day}_{inst.period}"], time_dependent=True)
            same = bool(np.array_equal(t2.TT, ten.TT) and np.array_equal(t2.DI, ten.DI) and np.array_equal(t2.DR, ten.DR))
            pred_check.append(same)
            assert same, f"rebuilt tensors differ for {name}"
            insts[name] = (inst, Tensors(ten.TT, ten.DI, ten.DR, t2.PRED))

    # ------------------------------------------------------------ collect the plans of every arm
    sel = []   # (inst, arm, seed, stage, routes, timing dict)
    for name in insts:
        for method in ARMS[:4]:
            for s in ([0] if method == "Greedy NN" else F["colony_seeds"]):
                r = p1[(p1.inst == name) & (p1.method == method) & (p1.seed == s) & (p1.K == K)].iloc[0]
                tm = dict(t_infer=r.t_infer, t_search=r.t_search, t_ls=r.ls_seconds, c_infer=r.c_infer,
                          c_search=r.c_search, c_ls=r.ls_cpu, ls_moves=r.ls_moves)
                sel.append((name, method, s, "before", plans[(name, "colony", method, s, "before")], tm))
                sel.append((name, method, s, "after", plans[(name, "colony", method, s, f"after_K{K}")], tm))
        # PyVRP, selected configuration, margin escalation as on the test set
        for s in F["pyvrp_seeds"]:
            if s == 0:
                g = p3[(p3.inst == name) & (p3["agg"] == agg) & (p3.margin >= m0 - 1e-12)].sort_values("margin")
                src = "pyvrp_grid"
            else:
                g = p3x[(p3x.inst == name) & (p3x.seed == s) & (p3x.tag == "seed")].sort_values("margin")
                src = "pyvrp_extra"
            tried = []
            for _, r in g.iterrows():
                tried.append(r)
                if r.td_feasible:
                    break
            r = tried[-1]
            tm = dict(t_infer=0.0, t_search=sum(x.pv_build_s + x.pv_solve_s for x in tried),
                      c_search=sum(x.pv_total_cpu for x in tried), t_ls=r.get("ls_seconds", np.nan),
                      c_ls=r.get("ls_cpu", np.nan), ls_moves=r.get("ls_moves", np.nan), margin=r.margin,
                      attempts=len(tried), pv_static=r.pv_cost, iters=r.iters)
            key = (name, src, agg, float(r.margin), int(r.iters), int(s))
            if not r.td_feasible:
                sel.append((name, "PyVRP", s, "before", None, tm))
                continue
            sel.append((name, "PyVRP", s, "before", plans[key + ("before",)], tm))
            sel.append((name, "PyVRP", s, "after", plans[key + ("after",)], tm))

    # ------------------------------------------------------------ metrics of every plan
    rows = []
    ref_alloc = {}
    for name, arm, s, stage, routes, tm in sel:
        inst, ten = insts[name]
        base = dict(inst=name, n=inst.n, day=inst.day, period=inst.period, arm=arm, seed=s, stage=stage, **tm)
        if routes is None:
            rows.append(dict(base, feasible=False))
            continue
        ev = Evaluator(inst, ten)
        p = ev.plan(routes)
        ve = net.edge_speed(W[f"oracle_{inst.day}_{inst.period}"]).tolist()
        e = evaluate(net, inst, ten, routes, ve)
        dep, cls = alloc(inst, routes)
        if stage == "before":
            ref_alloc[(name, arm, s)] = (dep, cls, len(routes))
        d0, c0, nv0 = ref_alloc.get((name, arm, s), (dep, cls, len(routes)))
        rows.append(dict(base, feasible=p["feasible"], plan_cost=p["cost"], dist_km=p["dist"] / 1000,
                         dur_h=p["dur"] / 3600, fuel_l=p["fuel"], co2_kg=p["fuel"] * C.CO2_KG_PER_L,
                         fixed=p["fixed"], nveh=p["nveh"], n_ldv=p["n_ldv"], n_mdv=p["n_mdv"], maxdur_h=p["maxdur"] / 3600,
                         depots_used=len(set(int(inst.g_dep[g]) for g, _ in routes)),
                         dep_changed=float(np.mean(dep != d0)), cls_changed=float(np.mean(cls != c0)),
                         real_cost=e["cost"], real_late=e["n_late"], real_overtime_min=e["overtime"] / 60))
    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(OUT_DIR, "pilot_metrics.csv"), index=False)
    ok = M[M.feasible.astype(bool)]

    # ------------------------------------------------------------ helper tables
    def fmt(x, d=2):
        return "–" if pd.isna(x) else f"{x:.{d}f}"

    L = []
    w = L.append
    w("# Validation pilot report: stronger-baseline experiment (E1)\n")
    w(f"Generated from `results_strongbl/` (pilot outputs). Frozen configuration written {F['created']}.\n")
    w("All numbers come from the **21 validation instances** (development days Feb 2–4, cross-fitted TCFMu forecasts, "
      "`cache/val_pool.pkl`). Planning cost = exact time-dependent, load-dependent objective (`strongbl.tdeval`, "
      "identical to the colony's planning cost). 'Realized (dev-day)' = execution under the realized speeds of the "
      "development day by the paper's executor; it is **descriptive only and was not used for any selection**.\n")
    w("**Pilot version 2.** Pilot v1 (archived in `results_strongbl/pilot_v1_superseded/`) under-budgeted PyVRP by "
      "about 5× (its wall-clock speed probe ran under CPU contention on unpinned cores of a hybrid CPU and ignored "
      "PyVRP's fixed start-up cost), which favoured LG-ACO. In v2 every worker is pinned to its own efficiency core, "
      "the PyVRP budget is calibrated by paired measurements (LG-ACO + TD-LS and PyVRP back to back in the same "
      "process), the realized budget is verified by a second paired run for every size and aggregation, and the "
      "whole pilot was re-run (colony costs are deterministic and identical to v1; their timings are new).\n")

    # 1. frozen settings
    w("## 1. Frozen settings and selection rationale\n")
    sl = F["selection"]
    w("| Setting | Frozen value | Rule (fixed in advance) | Evidence on validation |")
    w("|---|---|---|---|")
    w(f"| TD-LS neighbourhood K | {K} | K = 10 unless K = 20 changes the mean LS cost by ≥ 0.1 % | "
      f"mean change K=10→20: {F['k_rule_mean_change_pct']:+.4f} % |")
    w(f"| TD-LS operators (order) | {', '.join(F['ls_operators'])} | design document | — |")
    w(f"| PyVRP time aggregation | {agg} | lowest mean (PyVRP + TD-LS planning cost) / (greedy planning cost) among "
      f"aggregations with all 21 plans feasible | " + "; ".join(
          f"{a}: {sl[a]['mean_ratio_ls']:.4f} ({sl[a]['final_feasible']}/21 feasible)" for a in sl) + " |")
    w(f"| PyVRP starting margin | {m0} | smallest margin with ≥ 95 % TD-feasible plans at first solve | "
      + "; ".join(f"{a}: {sl[a]['feasible_share_by_margin']}" for a in sl) + " |")
    w(f"| Margin escalation | {F['margins']} | on a TD-infeasible plan the next margin is tried | — |")
    w(f"| PyVRP iterations (budget-matched) | {F['pyvrp_iters']} | paired calibration: per instance (LG-ACO + TD-LS CPU − a) / b "
      f"with PyVRP CPU = a + b · iterations (1,000 and 8,000 iterations, 2 repetitions); per size the median, rounded to 100 | "
      f"see §1a; paired verification {'passed' if F['budget_ok'] else 'FAILED'} (§1b) |")
    w(f"| PyVRP long reference (R5) | {F['pyvrp_long_iters']} | 10 × budget-matched | — |")
    w("| PyVRP solver parameters | package defaults (0.14.1) | not tuned | — |")
    w(f"| Optional arm O2 (LS in every colony iteration) | {'run' if F['run_o2'] else 'not run'} | run only if median "
      f"TD-LS call at n = 100 < 0.3 s | median {F['ls_n100_median_s']:.2f} s |")
    w(f"| Colony seeds / PyVRP seeds | {F['colony_seeds']} / {F['pyvrp_seeds']} | design | — |")
    w(f"| LG-ACO strength κ, network | {F['lg_strength']}, `{F['policy_file']}` | unchanged from the paper | "
      f"sha256 {F['policy_sha256'][:16]}… |\n")

    # 1a. calibration
    w("### 1a. PyVRP budget calibration (paired, pinned; validation instances)\n")
    w(f"Workers pinned to efficiency cores {F.get('worker_cores')} (logical CPUs 0–3 are the two hyper-threaded performance "
      "cores, 4–11 efficiency cores of about half the speed; measured). On each instance, in one process: LG-ACO (seed 0) + "
      "TD-LS and PyVRP (mean17, margin 0, seed 0) at 1,000 and 8,000 iterations, twice in alternating order. PyVRP CPU "
      "is build + solve (`process_time`), so the fixed start-up cost a (model building, initial solution) is part of the "
      "fit and of the budget.\n")
    w("| n | LG-ACO + TD-LS CPU s (median; min–max) | wall s (median) | PyVRP fixed a s (median; min–max) | "
      "b ms/iteration (median; min–max) | matched iterations per instance (min / median / max) | frozen iterations | "
      "wall / CPU (median; max) |")
    w("|---|---|---|---|---|---|---|---|")
    for n, h in p2.groupby("n"):
        w(f"| {n} | {h.lg_cpu.median():.2f}; {h.lg_cpu.min():.2f}–{h.lg_cpu.max():.2f} | {h.lg_wall.median():.2f} | "
          f"{h.a.median():.3f}; {h.a.min():.3f}–{h.a.max():.3f} | {1000 * h.b.median():.3f}; {1000 * h.b.min():.3f}–"
          f"{1000 * h.b.max():.3f} | {h.iters_match.min():.0f} / {h.iters_match.median():.0f} / {h.iters_match.max():.0f} | "
          f"{F['pyvrp_iters'][str(n)]} | {h.wall_over_cpu.median():.2f}; {h.wall_over_cpu.max():.2f} |")
    import ast
    reps = p2.lg_cpu_reps.apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else list(s))
    rep_cv = reps.apply(lambda s: np.std(s, ddof=1) / np.mean(s) * 100)
    w(f"\nRepeatability of the LG-ACO + TD-LS CPU time between the two calibration repetitions: median CV "
      f"{rep_cv.median():.1f} %, max {rep_cv.max():.1f} %.\n")
    # 1b. paired verification
    w("### 1b. Paired budget verification (±15 % criterion)\n")
    w("On each instance, in one pinned process: LG-ACO + TD-LS, PyVRP at the frozen iterations for every aggregation (at "
      "its starting margin), LG-ACO + TD-LS again (the mean of the two LG-ACO runs is the reference). Ratio = PyVRP CPU "
      "(build + solve) / LG-ACO + TD-LS CPU. Criterion: the median ratio of every size and aggregation within 0.85–1.15.\n")
    w("| n | aggregation | median ratio CPU (min–max over instances) | median ratio wall | LG-ACO + TD-LS CPU s | "
      "PyVRP CPU s | within ±15 % |")
    w("|---|---|---|---|---|---|---|")
    for (n, a), h in p3d.groupby(["n", "agg"]):
        r = h.ratio_cpu.median()
        w(f"| {n} | {a}{' (selected)' if a == agg else ''} | {r:.3f} ({h.ratio_cpu.min():.3f}–{h.ratio_cpu.max():.3f}) | "
          f"{h.ratio_wall.median():.3f} | {h.lg_cpu.median():.2f} | {h.pv_cpu.median():.2f} | "
          f"{'yes' if abs(r - 1) <= F['budget_tolerance'] else '**no**'} |")
    w(f"\nVerification result: **{'passed' if F['budget_ok'] else 'FAILED'}**. Budget accounting: the PyVRP arm then also "
      "receives TD-LS (and, on a TD-infeasible plan, further margin attempts), all of which is added to its reported time; "
      "PyVRP + TD-LS therefore uses slightly *more* computation than LG-ACO + TD-LS (by its TD-LS time; §7), i.e. the "
      "matching errs in favour of the baseline. The x0.5 / x2 / x10 budgets are deliberate sensitivity variants and are "
      "not matched.\n")

    # 2. per-instance results
    w("## 2. Results on all 21 validation instances (planning cost, GBP; mean over seeds; before → after TD-LS)\n")
    inst_tab = ok.groupby(["inst", "n", "arm", "stage"]).plan_cost.mean().unstack(["arm", "stage"])
    inst_tab.to_csv(os.path.join(OUT_DIR, "pilot_instances.csv"))
    w("| Instance | n | " + " | ".join(ARMS) + " |")
    w("|---|---|" + "---|" * len(ARMS))
    for (name, n), r in inst_tab.iterrows():
        cells = []
        for a in ARMS:
            b, af = r.get((a, "before"), np.nan), r.get((a, "after"), np.nan)
            cells.append(f"{fmt(b)} → **{fmt(af)}**")
        w(f"| {name} | {n} | " + " | ".join(cells) + " |")
    w("")
    # best arm after LS per instance
    aft = ok[ok.stage == "after"].groupby(["inst", "arm"]).plan_cost.mean().unstack()
    best = aft.idxmin(axis=1).value_counts()
    w("Lowest mean planning cost after TD-LS (instances): " + ", ".join(f"{a}: {int(c)}" for a, c in best.items()) + "\n")

    # 3/4. by size, before/after, all outcomes
    w("## 3–4. All arms before and after TD-LS, by size (means over instances of seed means)\n")
    w("Planning cost and the outcomes of the plan under the forecast; fuel and CO₂ are CMEM **estimates**. "
      "Realized (dev-day) is descriptive.\n")
    cols = ["plan_cost", "dist_km", "dur_h", "fuel_l", "co2_kg", "nveh", "n_ldv", "n_mdv", "depots_used",
            "real_cost", "real_late"]
    for n in (20, 50, 100):
        w(f"**n = {n}**\n")
        w("| Arm | Stage | Planning cost | Distance km | Duration h | Fuel L (est.) | CO₂ kg (est.) | Vehicles | "
          "Light | Medium | Depots used | Realized cost (dev-day) | Late routes (dev-day, total) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        g = ok[ok.n == n]
        for a in ARMS:
            for st in ("before", "after"):
                h = g[(g.arm == a) & (g.stage == st)]
                if not len(h):
                    continue
                im = h.groupby("inst")[cols].mean()
                w(f"| {a} | {st} | {fmt(im.plan_cost.mean())} | {fmt(im.dist_km.mean(), 1)} | {fmt(im.dur_h.mean())} | "
                  f"{fmt(im.fuel_l.mean(), 1)} | {fmt(im.co2_kg.mean(), 1)} | {fmt(im.nveh.mean())} | {fmt(im.n_ldv.mean())} | "
                  f"{fmt(im.n_mdv.mean())} | {fmt(im.depots_used.mean())} | {fmt(im.real_cost.mean())} | {int(h.real_late.sum())} |")
        w("")

    # LS effect and gaps
    w("### Effect of TD-LS per arm (planning cost, mean of instance-level % change; min / max over instances)\n")
    w("| Arm | n = 20 | n = 50 | n = 100 |")
    w("|---|---|---|---|")
    piv = ok.groupby(["inst", "n", "arm", "stage"]).plan_cost.mean().unstack("stage").reset_index()
    piv["chg"] = 100 * (piv["after"] / piv["before"] - 1)
    for a in ARMS:
        cells = []
        for n in (20, 50, 100):
            x = piv[(piv.arm == a) & (piv.n == n)].chg
            cells.append(f"{x.mean():+.2f} % ({x.min():+.2f} / {x.max():+.2f})")
        w(f"| {a} | " + " | ".join(cells) + " |")
    w("")
    w("### Gap to LG-ACO before and after TD-LS (planning cost, mean of instance-level % difference of the arm to LG-ACO)\n")
    w("Descriptive only (21 validation instances; no test).\n")
    w("| Arm | n | before TD-LS | after TD-LS (arm + TD-LS vs LG-ACO + TD-LS) | arm better than LG-ACO after TD-LS (instances) |")
    w("|---|---|---|---|---|")
    im = ok.groupby(["inst", "n", "arm", "stage"]).plan_cost.mean().unstack(["arm", "stage"])
    for a in ARMS:
        if a == "LG-ACO":
            continue
        for n in (20, 50, 100):
            x = im[im.index.get_level_values("n") == n]
            b = 100 * (x[(a, "before")] / x[("LG-ACO", "before")] - 1)
            af = 100 * (x[(a, "after")] / x[("LG-ACO", "after")] - 1)
            w(f"| {a} | {n} | {b.mean():+.2f} % | {af.mean():+.2f} % | {int((af < 0).sum())}/{int(af.notna().sum())} |")
    w("")
    w("### Same comparison on the realized (dev-day) cost (descriptive)\n")
    w("| Arm | n | before | after |")
    w("|---|---|---|---|")
    imr = ok.groupby(["inst", "n", "arm", "stage"]).real_cost.mean().unstack(["arm", "stage"])
    for a in ARMS:
        if a == "LG-ACO":
            continue
        for n in (20, 50, 100):
            x = imr[imr.index.get_level_values("n") == n]
            b = 100 * (x[(a, "before")] / x[("LG-ACO", "before")] - 1)
            af = 100 * (x[(a, "after")] / x[("LG-ACO", "after")] - 1)
            w(f"| {a} | {n} | {b.mean():+.2f} % | {af.mean():+.2f} % |")
    w("")

    # 5. allocation changes
    w("## 5. Depot and vehicle-class allocation changes made by TD-LS\n")
    w("Share of customers whose depot or vehicle class changed between the start plan and the TD-LS result; "
      "applied moves per neighbourhood (sum over runs).\n")
    w("| Arm | n | depot changed | class changed | vehicles before → after | light before → after | medium before → after |")
    w("|---|---|---|---|---|---|---|")
    for a in ARMS:
        for n in (20, 50, 100):
            h = ok[(ok.arm == a) & (ok.n == n)]
            be, af = h[h.stage == "before"], h[h.stage == "after"]
            w(f"| {a} | {n} | {100 * af.dep_changed.mean():.1f} % | {100 * af.cls_changed.mean():.1f} % | "
              f"{be.nveh.mean():.2f} → {af.nveh.mean():.2f} | {be.n_ldv.mean():.2f} → {af.n_ldv.mean():.2f} | "
              f"{be.n_mdv.mean():.2f} → {af.n_mdv.mean():.2f} |")
    w("")
    mv = p1[p1.K == K].groupby("method")[[c for c in p1.columns if c.startswith("mv_")]].sum()
    w("Applied TD-LS moves by neighbourhood (colony and greedy starts, frozen K, all seeds):\n")
    w("| Start | " + " | ".join(c[3:] for c in mv.columns) + " |")
    w("|---|" + "---|" * len(mv.columns))
    for a, r in mv.iterrows():
        w(f"| {a} | " + " | ".join(str(int(v)) for v in r.values) + " |")
    pvm = p3[(p3["agg"] == agg)]
    w("")

    # 6. feasibility
    w("## 6. Feasibility\n")
    w(f"* Colony and greedy plans (before and after TD-LS): {int((~M[M.arm != 'PyVRP'].feasible.astype(bool)).sum())} "
      f"infeasible of {int((M.arm != 'PyVRP').sum())} (capacity, duration ≤ 8 h under the forecast, vehicle-group limits, "
      "every customer once).")
    w(f"* PyVRP grid: {int(p3.pv_feasible.sum())}/{len(p3)} solutions feasible for PyVRP's static model; "
      f"{int(p3.td_feasible.sum())}/{len(p3)} feasible under the exact time-dependent evaluation.")
    w("* TD-feasible share of PyVRP plans at the first solve, by aggregation and margin:\n")
    sh = p3.groupby(["agg", "margin"]).td_feasible.mean().unstack()
    w("| Aggregation | " + " | ".join(f"margin {m}" for m in sh.columns) + " |")
    w("|---|" + "---|" * len(sh.columns))
    for a, r in sh.iterrows():
        w(f"| {a} | " + " | ".join(f"{100 * v:.0f} %" for v in r.values) + " |")
    pv = M[M.arm == "PyVRP"]
    w(f"\n* Selected configuration ({agg}, start margin {m0}), seeds {F['pyvrp_seeds']}: "
      f"{int(pv[pv.stage == 'before'].feasible.astype(bool).sum())}/{len(pv[pv.stage == 'before'])} plans TD-feasible after "
      f"escalation; escalations needed: {int((pv[pv.stage == 'before'].attempts > 1).sum())}.")
    w(f"* Realized late routes on the development days (descriptive): " + ", ".join(
        f"{a}: {int(ok[(ok.arm == a) & (ok.stage == 'before')].real_late.sum())} → {int(ok[(ok.arm == a) & (ok.stage == 'after')].real_late.sum())}"
        for a in ARMS) + " (before → after TD-LS, summed over runs).\n")

    # 7. runtime
    w("## 7. Runtime (seconds, medians per size; CPU / wall; 4 parallel single-threaded workers, each pinned to its own "
      "efficiency core)\n")
    w(f"Hardware: {env.get('cpu_name')} ({env.get('cores')} cores / {env.get('logical')} threads; 2 performance + 8 efficiency "
      f"cores), {env.get('ram_gb')} GB RAM, {env.get('platform')}, Windows 'Balanced' power plan, laptop in interactive use; "
      f"Python {env.get('python', '').split()[0]}, NumPy {env.get('numpy')}, PyTorch {env.get('torch')}, PyVRP {env.get('pyvrp')}. "
      "Tensor construction is shared by all arms and not included (the validation tensors were precomputed). Colony / greedy "
      "timings from phase 1, PyVRP from the grid (selected configuration, including all margin attempts) and its seed runs; "
      "the paired comparison of §1b is the authoritative like-for-like budget comparison.\n")
    w("| Arm | n | inference CPU / wall | colony or PyVRP search CPU / wall | TD-LS CPU / wall | total CPU / wall | "
      "TD-LS moves |")
    w("|---|---|---|---|---|---|---|")
    for a in ARMS:
        for n in (20, 50, 100):
            h = M[(M.arm == a) & (M.n == n) & (M.stage == "before")]
            tot = h.t_infer.fillna(0) + h.t_search + h.t_ls.fillna(0)
            ctot = h.c_infer.fillna(0) + h.c_search + h.c_ls.fillna(0)
            w(f"| {a} | {n} | {fmt(h.c_infer.fillna(0).median(), 3)} / {fmt(h.t_infer.fillna(0).median(), 3)} | "
              f"{fmt(h.c_search.median())} / {fmt(h.t_search.median())} | {fmt(h.c_ls.median())} / {fmt(h.t_ls.median())} | "
              f"{fmt(ctot.median())} / {fmt(tot.median())} | {fmt(h.ls_moves.median(), 0)} |")
    hit = int(p1.get("hit_move_cap", pd.Series([False])).astype(bool).sum()) + int(
        p3.get("ls_moves", pd.Series([0])).fillna(0).ge(100000).sum())
    w(f"\nTD-LS is the same procedure for every start (K = {K}, the nine neighbourhoods in the frozen order, best improvement, "
      "VND restarted after every improving move, stop at a local optimum, safety cap 100,000 moves): no time limit, so its "
      f"stopping rule does not depend on the arm. Runs that hit the move cap: {hit}. Its time is counted in the total of "
      "every arm in the same way (total = inference + search + TD-LS).")
    w("\nTiming repeatability (3 sequential repetitions, 1 worker pinned to an efficiency core, seed 0; PyVRP = build + solve):\n")
    w("| Instance | n | LG-ACO + TD-LS wall s (mean ± sd) | CPU s | PyVRP solve wall s (mean ± sd) | CPU s |")
    w("|---|---|---|---|---|---|")
    for (name, n), h in p5.groupby(["inst", "n"]):
        w(f"| {name} | {n} | {h.lg_total_s.mean():.2f} ± {h.lg_total_s.std():.2f} | {h.lg_total_cpu.mean():.2f} | "
          f"{h.pv_solve_s.mean():.2f} ± {h.pv_solve_s.std():.2f} | {h.pv_solve_cpu.mean():.2f} |")
    w("")

    # 8. PyVRP approximation
    w("## 8. PyVRP: static approximation and exact evaluation\n")
    w("PyVRP solves a **static** model: travel times and arc costs averaged over the departure slots of the chosen "
      "aggregation, fuel priced at **half load**, integer costs (10⁻⁴ GBP). It is not an exact solver for our problem. "
      "Each PyVRP plan was re-scored with the exact time-dependent, load-dependent evaluator.\n")
    w("*Best solution retained.* PyVRP 0.14.1 (`IteratedLocalSearch.run`) keeps a global `best` that is replaced only when "
      "a candidate has a strictly lower `CostEvaluator.cost`, which equals the integer maximum (9.22·10¹⁸) for every "
      "infeasible solution (checked directly); after the exhaustive search on a new best, the result replaces `best` only "
      "if it is feasible. `Result.best` is therefore the best *feasible* solution found during the whole search (under the "
      "static model; restarts start from it), and the wrapper uses `Result.best` and records its feasibility.\n")
    g3 = p3.copy()
    g3["static_gbp"] = g3.pv_cost / 1e4 + C.C_DRIVER * C.SERVICE_S * g3.n
    g3["approx_err"] = 100 * (g3.static_gbp / g3.td_plan - 1)
    w("| Aggregation | n | static objective vs exact planning cost of the same plan (mean %, min / max) | "
      "exact cost before → after TD-LS (feasible plans) |")
    w("|---|---|---|---|")
    for (a, n), h in g3.groupby(["agg", "n"]):
        f_ = h[h.td_feasible.astype(bool)]
        w(f"| {a} | {n} | {h.approx_err.mean():+.2f} % ({h.approx_err.min():+.2f} / {h.approx_err.max():+.2f}) | "
          f"{f_.td_plan.mean():.2f} → {f_.ls_plan.mean():.2f} |")
    w("")

    # 9. seed variability and sensitivity
    w("## 9. Seed variability and sensitivity\n")
    cvt = M[M.feasible.astype(bool)].groupby(["arm", "stage", "n", "inst"]).plan_cost.agg(
        lambda s: s.std(ddof=1) / s.mean() * 100 if len(s) > 1 else np.nan).groupby(["arm", "stage", "n"]).mean().unstack("n")
    w("Mean within-instance coefficient of variation of the planning cost over seeds (%):\n")
    w("| Arm | Stage | n = 20 | n = 50 | n = 100 |")
    w("|---|---|---|---|---|")
    for (a, st), r in cvt.iterrows():
        if a == "Greedy NN":
            w(f"| {a} | {st} | deterministic (one run) | – | – |")
            continue
        w(f"| {a} | {st} | " + " | ".join(fmt(r.get(n), 2) for n in (20, 50, 100)) + " |")
    w("\nSensitivity of the TD-LS result to K (planning cost after TD-LS, K = 20 vs K = 10):\n")
    wk = p1.pivot_table(index=["inst", "n", "method", "seed"], columns="K", values="plan_after").reset_index()
    wk["d"] = 100 * (wk[20] / wk[10] - 1)
    w("| Start | n = 20 | n = 50 | n = 100 |")
    w("|---|---|---|---|")
    for a, h in wk.groupby("method"):
        w(f"| {a} | " + " | ".join(f"{h[h.n == n].d.mean():+.3f} %" for n in (20, 50, 100)) + " |")
    w("\nSensitivity of PyVRP + TD-LS to the aggregation (mean ratio to the greedy planning cost; lower is better) and "
      "to the budget (selected aggregation and margin, seed 0):\n")
    w("| Variant | n = 20 | n = 50 | n = 100 | all |")
    w("|---|---|---|---|---|")
    gr = M[(M.arm == "Greedy NN") & (M.stage == "before")].set_index("inst").plan_cost
    for a in sl:
        h = p3[(p3["agg"] == a) & (p3.margin >= sl[a]["margin0"] - 1e-12)].sort_values("margin")
        fin = h[h.td_feasible.astype(bool)].groupby("inst").first()
        fin["ratio"] = fin.ls_plan / gr.reindex(fin.index)
        w(f"| aggregation {a} (start margin {sl[a]['margin0']}) | " + " | ".join(
            fmt(fin[fin.n == n].ratio.mean(), 4) for n in (20, 50, 100)) + f" | {fmt(fin.ratio.mean(), 4)} |")
    for tag in sorted(p3x.tag.unique()):
        if not tag.startswith("budget"):
            continue
        h = p3x[(p3x.tag == tag) & (p3x.td_feasible.astype(bool))].groupby("inst").last()
        h["ratio"] = h.ls_plan / gr.reindex(h.index)
        w(f"| budget {tag[7:]} (iterations {sorted(h.iters.unique().tolist())}) | " + " | ".join(
            fmt(h[h.n == n].ratio.mean(), 4) for n in (20, 50, 100)) + f" | {fmt(h.ratio.mean(), 4)} |")
    base = p3[(p3["agg"] == agg) & (p3.margin >= m0 - 1e-12)].sort_values("margin")
    base = base[base.td_feasible.astype(bool)].groupby("inst").first()
    base["ratio"] = base.ls_plan / gr.reindex(base.index)
    w(f"| budget ×1 (selected) | " + " | ".join(fmt(base[base.n == n].ratio.mean(), 4) for n in (20, 50, 100))
      + f" | {fmt(base.ratio.mean(), 4)} |")
    w(f"\nDeterminism of PyVRP (identical routes and cost on repeat, 3 instances): {bool(p4.identical.all())}.\n")

    # 10. leakage
    w("## 10. No test-instance information in the selection\n")
    w("* Instances: the 21 validation instances of `cache/val_pool.pkl` (days "
      f"{sorted(set(int(i.day) for i, _ in pool))}, instance seed 200); asserted in this report. No test day (Feb 5–8), "
      "test instance or test-day forecast was loaded by the pilot (`scripts/20a_strong_pilot.py` reads only `val_pool.pkl`, "
      "`policy_gnn_s0.pt` and `embedding.npz`).")
    w("* Selection criteria use planning costs under the cross-fitted development-day forecasts only. The development-day "
      "realized speeds were used in this report for description, after the configuration had been frozen.")
    w("* The trained network, κ = 0.5 and all colony parameters are unchanged from the paper.")
    w("* The PyVRP budget (phase 2 calibration, phase 3d verification), the time aggregation and the starting margin "
      "(phase 3) were determined on these validation instances only; the test script reads them from "
      "`frozen_config.json` and changes nothing.")
    w("* The only contact with test instances so far was the reproduction check (step 2: three test instances, colony "
      "re-runs compared with `results/benchmark.csv`), which involves no new method and no setting of this experiment; "
      "no PyVRP or TD-LS run has been made on a test instance.\n")

    # 11. v1 vs v2
    w("## 11. Effect of the corrected budget on PyVRP (pilot v1 vs v2, validation)\n")
    v1dir = os.path.join(OUT_DIR, "pilot_v1_superseded")
    v1 = pd.read_csv(os.path.join(v1dir, "pilot_metrics.csv"))
    F1 = json.load(open(os.path.join(v1dir, "frozen_config.json")))
    v1g = pd.read_csv(os.path.join(v1dir, "pilot_grid.csv"))
    w(f"v1: iterations {F1['pyvrp_iters']}, aggregation {F1['aggregation']}, start margin {F1['margin0']}; "
      f"v2: iterations {F['pyvrp_iters']}, aggregation {agg}, start margin {m0}.\n")
    w("| n | PyVRP CPU s per solve v1 → v2 (median) | PyVRP planning cost v1 → v2 | PyVRP + TD-LS v1 → v2 | "
      "gap of PyVRP + TD-LS to LG-ACO + TD-LS v1 → v2 | instances where PyVRP + TD-LS < LG-ACO + TD-LS v1 → v2 |")
    w("|---|---|---|---|---|---|")
    v2g = p3[(p3["agg"] == agg) & (p3.margin == m0)]
    v1s = v1g[(v1g["agg"] == F1["aggregation"]) & (v1g.margin == F1["margin0"])]
    for n in (20, 50, 100):
        cells = []
        for D in (v1, M):
            d = D[D.feasible.astype(bool) & (D.n == n)]
            x = d.groupby(["inst", "arm", "stage"]).plan_cost.mean().unstack(["arm", "stage"])
            gap = 100 * (x[("PyVRP", "after")] / x[("LG-ACO", "after")] - 1)
            cells.append((x[("PyVRP", "before")].mean(), x[("PyVRP", "after")].mean(), gap.mean(),
                          int((gap < 0).sum()), int(gap.notna().sum())))
        (b1, a1, g1, w1, t1), (b2, a2, g2, w2, t2) = cells
        w(f"| {n} | {v1s[v1s.n == n].pv_total_cpu.median():.2f} → {v2g[v2g.n == n].pv_total_cpu.median():.2f} | "
          f"{b1:.2f} → {b2:.2f} | {a1:.2f} → {a2:.2f} | {g1:+.2f} % → {g2:+.2f} % | {w1}/{t1} → {w2}/{t2} |")
    w("")

    # 12. preservation
    w("## 12. Preservation of superseded and original results\n")
    import subprocess
    root = os.path.dirname(os.path.dirname(OUT_DIR))
    rev = os.path.basename(os.path.dirname(OUT_DIR))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", f"{rev}/results", f"{rev}/lgaco", f"{rev}/cache",
                            f"{rev}/scripts", f"{rev}/tests"], cwd=root, capture_output=True, text=True).stdout.split("\n")
    dirty = [d for d in dirty if d.strip() and not d.startswith("??")]
    w(f"* Tracked source, results and cache files (`{rev}/results`, `lgaco`, `cache`, `scripts`, `tests`): "
      f"{'no modifications (git status clean; new files are untracked additions)' if not dirty else 'MODIFIED: ' + '; '.join(dirty)}.")
    start = os.path.getmtime(os.path.join(OUT_DIR, "repro.csv"))
    paper = os.path.join(os.path.dirname(OUT_DIR), "paper")
    protected = [f for f in os.listdir(paper) if f.endswith((".tex", ".bib")) or f.startswith("RESPONSE")]
    for sub in ("tables", "figures"):
        if os.path.isdir(os.path.join(paper, sub)):
            protected += [os.path.join(sub, f) for f in os.listdir(os.path.join(paper, sub))]
    late = [f for f in protected if os.path.getmtime(os.path.join(paper, f)) > start]
    w(f"* Manuscript, supplement and response letter (`{rev}/paper`, git-ignored; {len(protected)} .tex/.bib/table/figure/"
      f"response files): {'none modified since this experiment started' if not late else 'MODIFIED: ' + ', '.join(late)} "
      "(file modification times vs. the first output of this experiment, `repro.csv`).")
    cache = os.path.join(os.path.dirname(OUT_DIR), "cache")
    late_c = [f for f in os.listdir(cache) if os.path.getmtime(os.path.join(cache, f)) > start]
    w(f"* `{rev}/cache` (validation pool, windows, network weights): "
      f"{'none modified since this experiment started' if not late_c else 'MODIFIED: ' + ', '.join(late_c)}.")
    kept = sorted(os.listdir(v1dir))
    w(f"* Superseded pilot outputs preserved in `results_strongbl/pilot_v1_superseded/` ({len(kept)} entries: "
      + ", ".join(f"`{k}`" for k in kept) + "), with a README describing each defect.\n")
    open(os.path.join(OUT_DIR, "pilot_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("written pilot_report.md,", len(M), "plans")


if __name__ == "__main__":
    main()
