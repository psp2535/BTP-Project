"""Aggregate the benchmark into the tables of the paper.

Reads results/benchmark.csv (+ curves) and writes results/analysis.json and
results/tables.txt (human-readable).  All comparisons are paired over
instances; stochastic methods are first averaged over their ACO seeds."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.stats import fmt_p, paired  # noqa: E402

CHECK = (1, 2, 5, 10, 25, 50, 100)
MAIN = ["Greedy NN", "Classical ACO", "TD-ACO (profile)", "TD-ACO", "TD-ACO-CA", "LG-ACO", "LG-ACO (k=1)", "TD-ACO (oracle)"]
PAIRS = [  # (candidate, reference, label)
    ("LG-ACO", "TD-ACO", "learned visibility (LG-ACO vs TD-ACO)"),
    ("TD-ACO", "Classical ACO", "time-dependent forecasts (TD-ACO vs Classical ACO)"),
    ("LG-ACO", "TD-ACO-CA", "LG-ACO vs class-aware TD-ACO"),
    ("TD-ACO-CA", "TD-ACO", "class-aware rule (TD-ACO-CA vs TD-ACO)"),
    ("TD-ACO", "TD-ACO (profile)", "TCFMu vs historical profile (TD-ACO)"),
    ("LG-ACO", "Classical ACO", "full framework (LG-ACO vs Classical ACO)"),
    ("TD-ACO", "Greedy NN", "colony search (TD-ACO vs greedy)"),
    ("TD-ACO (oracle)", "TD-ACO", "perfect information (oracle vs TCFMu, TD-ACO)"),
    ("LG-ACO coord", "LG-ACO", "coordinates instead of GNN embedding"),
    ("LG-ACO nofeat", "LG-ACO", "no node-identity inputs"),
    ("LG-ACO nofeat", "LG-ACO coord", "no node-identity inputs vs coordinates"),
    ("LG-ACO ph-trained", "LG-ACO", "pheromone-aware training"),
    ("TD-ACO no-pheromone", "TD-ACO", "TD-ACO without pheromone"),
    ("LG-ACO no-pheromone", "LG-ACO", "LG-ACO without pheromone"),
    ("LG-ACO no-pheromone", "TD-ACO no-pheromone", "learned visibility, no pheromone"),
    ("LG-ACO arcs-only", "TD-ACO", "arc corrections only vs TD-ACO"),
    ("LG-ACO start/end-only", "TD-ACO", "start/end corrections only vs TD-ACO"),
    ("LG-ACO", "TD-ACO (oracle)", "LG-ACO (forecast) vs TD-ACO (oracle)"),
    ("LG-ACO (k=1)", "LG-ACO", "full-strength correction (k=1) vs LG-ACO"),
    ("LG-ACO (k=1)", "TD-ACO", "full-strength correction (k=1) vs TD-ACO"),
    ("LG-ACO (k=1)", "TD-ACO-CA", "full-strength correction (k=1) vs TD-ACO-CA"),
    ("LG-ACO no-pheromone (k=1)", "LG-ACO (k=1)", "k=1: without pheromone"),
    ("LG-ACO arcs-only (k=1)", "TD-ACO", "k=1: arc corrections only vs TD-ACO"),
    ("LG-ACO start/end-only (k=1)", "TD-ACO", "k=1: start/end corrections only vs TD-ACO"),
]


def main(tag=""):
    df = pd.read_csv(os.path.join(C.RESULTS_DIR, f"benchmark{tag}.csv"))
    df["km"] = df["dist"] / 1000.0
    df["hours"] = df["dur"] / 3600.0
    df["delay_h"] = (df["travel"] - df["ff_time"]) / 3600.0
    df["cong_share"] = 100.0 * df["dist_cong"] / df["dist"]
    df["slow_share"] = 100.0 * (df["dist_cong"] + df["dist_mod"]) / df["dist"]
    df["kmh"] = df["dist"] / df["travel"] * 3.6
    num = ["cost", "plan_cost", "km", "hours", "fuel", "co2", "nveh", "n_late", "overtime", "seconds", "delay_h",
           "cong_share", "slow_share", "kmh", "n_ldv", "n_mdv", "served", "t_iter", "t_infer", "t_tensors", "fixed"] + \
          [f"real_{k}" for k in CHECK] + [f"plan_{k}" for k in CHECK]
    num = [c for c in num if c in df.columns]
    inst = df.groupby(["inst", "n", "day", "period", "method"])[num].mean().reset_index()
    out, lines = {}, []
    P = lambda *a: lines.append(" ".join(str(x) for x in a))  # noqa: E731

    # ---------------- Table: main results per size
    out["main"] = {}
    for n, g in inst.groupby("n"):
        piv = {c: g.pivot(index="inst", columns="method", values=c) for c in num}
        P(f"\n=== n = {n}  ({piv['cost'].shape[0]} instances) ===")
        P(f"{'method':22s} {'cost':>9s} {'gap%':>7s} {'km':>8s} {'hours':>7s} {'fuel L':>7s} {'CO2 kg':>7s} {'veh':>5s} {'late':>5s} {'sec':>7s}")
        out["main"][int(n)] = {}
        for m in [x for x in MAIN + [p[0] for p in PAIRS] if x in piv["cost"].columns]:
            if m in out["main"][int(n)]:
                continue
            r = {c: float(piv[c][m].mean()) for c in num if m in piv[c].columns}
            r["gap_vs_td"] = float((100 * (piv["cost"][m] - piv["cost"]["TD-ACO"]) / piv["cost"]["TD-ACO"]).mean())
            r["unserved"] = float((n - piv["served"][m]).mean())
            out["main"][int(n)][m] = r
            P(f"{m:22s} {r['cost']:9.2f} {r['gap_vs_td']:+7.2f} {r['km']:8.1f} {r['hours']:7.2f} {r['fuel']:7.1f} {r['co2']:7.1f} "
              f"{r['nveh']:5.2f} {r['n_late']:5.2f} {r['seconds']:7.2f}")

    # ---------------- paired comparisons (realised cost), per size and pooled
    out["paired"] = {}
    P("\n=== paired differences in realised cost (candidate vs reference, % ; negative = candidate better) ===")
    for cand, ref, label in PAIRS:
        out["paired"][label] = {}
        for n in list(sorted(inst.n.unique())) + ["all"]:
            g = inst if n == "all" else inst[inst.n == n]
            piv = g.pivot(index="inst", columns="method", values="cost")
            if cand not in piv.columns or ref not in piv.columns:
                continue
            s = paired(piv[cand].values, piv[ref].values)
            out["paired"][label][str(n)] = s
            P(f"{label:52s} n={str(n):4s} {s['mean']:+6.2f}% [{s['lo']:+6.2f}, {s['hi']:+6.2f}] p={fmt_p(s['p']):7s} W/T/L {s['win']}/{s['tie']}/{s['loss']}")

    # ---------------- paired differences of the other metrics for the key comparisons
    out["paired_metrics"] = {}
    P("\n=== paired differences per metric (pooled over sizes) ===")
    for cand, ref, label in PAIRS[:6] + [p for p in PAIRS if p[0] == "LG-ACO (k=1)" and p[1] == "TD-ACO"]:
        out["paired_metrics"][label] = {}
        for c in ["cost", "km", "hours", "fuel", "nveh", "delay_h", "slow_share", "cong_share", "kmh"]:
            piv = inst.pivot(index="inst", columns="method", values=c)
            if cand not in piv.columns or ref not in piv.columns:
                continue
            ok = (piv[ref].abs() > 1e-9)
            s = paired(piv[cand][ok].values, piv[ref][ok].values)
            s["abs_mean"] = float((piv[cand] - piv[ref]).mean())
            out["paired_metrics"][label][c] = s
            P(f"{label:52s} {c:11s} {s['mean']:+6.2f}% [{s['lo']:+6.2f}, {s['hi']:+6.2f}] p={fmt_p(s['p'])} abs {s['abs_mean']:+.3f}")

    # ---------------- convergence at equal budgets
    out["convergence"] = {}
    P("\n=== equal-budget quality: realised cost relative to TD-ACO at 100 iterations (%) ===")
    for n, g in inst.groupby("n"):
        ref = g[g.method == "TD-ACO"].set_index("inst")["real_100"]
        out["convergence"][int(n)] = {}
        for m in ["Classical ACO", "TD-ACO (profile)", "TD-ACO", "TD-ACO-CA", "LG-ACO", "LG-ACO (k=1)", "TD-ACO (oracle)",
                  "TD-ACO no-pheromone", "LG-ACO no-pheromone", "LG-ACO no-pheromone (k=1)", "LG-ACO ph-trained",
                  "LG-ACO coord", "LG-ACO nofeat"]:
            gm = g[g.method == m].set_index("inst")
            if gm.empty:
                continue
            row = {k: float((100 * (gm[f"real_{k}"] - ref) / ref).mean()) for k in CHECK}
            out["convergence"][int(n)][m] = row
            P(f"n={n:4d} {m:22s} " + " ".join(f"it{k}:{row[k]:+6.2f}" for k in CHECK))

    # iterations and seconds needed to reach the common target (planning cost of TD-ACO after 100 iterations + 1 %)
    cur = np.load(os.path.join(C.RESULTS_DIR, f"benchmark_curves{tag}.npz"))
    rows = []
    keys = list(cur.keys())
    names = sorted({k.split("|")[0] for k in keys})
    for name in names:
        seeds = sorted({k.split("|")[2] for k in keys if k.startswith(name + "|TD-ACO|")})
        if not seeds:
            continue
        target = np.mean([cur[f"{name}|TD-ACO|{s}"][0][-1] for s in seeds])
        for m in ("TD-ACO", "TD-ACO-CA", "LG-ACO", "LG-ACO (k=1)", "LG-ACO ph-trained", "TD-ACO no-pheromone",
                  "LG-ACO no-pheromone", "LG-ACO coord", "LG-ACO nofeat"):
            for s in seeds:
                k = f"{name}|{m}|{s}"
                if k not in cur:
                    continue
                best, tim = cur[k]
                for tol in (0.0, 0.01, 0.02):
                    hit = np.nonzero(best <= target * (1 + tol))[0]
                    rows.append(dict(inst=name, n=int(name.split("_n")[1].split("_")[0]), method=m, seed=s, tol=tol,
                                     reached=len(hit) > 0, iters=int(hit[0] + 1) if len(hit) else np.nan,
                                     secs=float(tim[hit[0]]) if len(hit) else np.nan, t100=float(tim[-1])))
    tt = pd.DataFrame(rows)
    out["time_to_target"] = {}
    P("\n=== iterations / seconds to reach the TD-ACO(100 it) planning cost (+tolerance) ===")
    if len(tt):
        for (n, tol, m), g in tt.groupby(["n", "tol", "method"]):
            r = dict(reached=float(g.reached.mean()), iters_median=float(g.iters.median()), iters_mean=float(g.iters.mean()),
                     secs_median=float(g.secs.median()), t100=float(g.t100.mean()))
            out["time_to_target"][f"{n}|{tol}|{m}"] = r
            P(f"n={n:4d} tol={tol:.2f} {m:20s} reached {100 * r['reached']:5.1f}%  median it {r['iters_median']:6.1f}  mean it {r['iters_mean']:6.1f}  median s {r['secs_median']:6.2f}  (100 it = {r['t100']:.2f} s)")

    # ---------------- scenarios: by day type and dispatch period
    out["scenario"] = {}
    P("\n=== scenarios: mean realised cost gap to TD-ACO (%) ===")
    inst["daytype"] = np.where(inst.day == 3, "pre-holiday (Feb 5)", "holiday (Feb 6-8)")
    for col in ("daytype", "period"):
        for val, g in inst.groupby(col):
            piv = g.pivot(index="inst", columns="method", values="cost")
            row = {m: float((100 * (piv[m] - piv["TD-ACO"]) / piv["TD-ACO"]).mean()) for m in MAIN if m in piv.columns}
            row["n_inst"] = int(len(piv))
            for cand, ref in (("LG-ACO", "TD-ACO"), ("TD-ACO", "Classical ACO"), ("TD-ACO", "TD-ACO (profile)")):
                if cand in piv.columns and ref in piv.columns:
                    row[f"{cand} vs {ref}"] = paired(piv[cand].values, piv[ref].values)
            out["scenario"][f"{col}={val}"] = row
            P(f"{col}={val:22s} " + " ".join(f"{m}:{row[m]:+.2f}" for m in MAIN if m in row))
            for k, s in row.items():
                if isinstance(s, dict):
                    P(f"      {k:28s} {s['mean']:+6.2f}% [{s['lo']:+6.2f}, {s['hi']:+6.2f}] p={fmt_p(s['p'])}")

    # ---------------- ACO seed variability
    sd = df.groupby(["inst", "n", "method"])["cost"].agg(["mean", "std"]).reset_index()
    sd["cv"] = 100 * sd["std"] / sd["mean"]
    out["seed_cv"] = {f"{n}|{m}": float(g.cv.mean()) for (n, m), g in sd.groupby(["n", "method"]) if m in MAIN}
    out["counts"] = dict(instances=int(inst.inst.nunique()), rows=int(len(df)), aco_seeds=int(df.aco_seed.nunique()),
                         per_size={int(k): int(v) for k, v in inst.groupby("n").inst.nunique().items()})

    # ---------------- fleet mix and cost components of the main methods
    out["mix"] = {}
    P("\n=== fleet mix and cost components (means per instance) ===")
    df["fuel_cost"] = C.C_FUEL * df["fuel"]
    df["driver_cost"] = C.C_DRIVER * df["dur"]
    comp = df.groupby(["inst", "n", "method"])[["fixed", "fuel_cost", "driver_cost", "n_ldv", "n_mdv", "cost"]].mean().reset_index()
    for (n, m), g in comp.groupby(["n", "method"]):
        if m not in MAIN + ["LG-ACO arcs-only", "LG-ACO start/end-only", "LG-ACO coord", "LG-ACO nofeat", "LG-ACO ph-trained"]:
            continue
        r = {c: float(g[c].mean()) for c in ["fixed", "fuel_cost", "driver_cost", "n_ldv", "n_mdv", "cost"]}
        out["mix"][f"{n}|{m}"] = r
        P(f"n={n:4d} {m:22s} fixed {r['fixed']:8.2f} fuel {r['fuel_cost']:8.2f} driver {r['driver_cost']:8.2f} LDV {r['n_ldv']:5.2f} MDV {r['n_mdv']:5.2f}")

    # ---------------- planning cost vs realised cost (effect of forecast error on the executed plan)
    out["plan_vs_real"] = {}
    P("\n=== realised minus planned cost (% of planned), mean over instances ===")
    for (n, m), g in inst.groupby(["n", "method"]):
        if m in MAIN:
            v = float((100 * (g["cost"] - g["plan_cost"]) / g["plan_cost"]).mean())
            out["plan_vs_real"][f"{n}|{m}"] = v
            P(f"n={n:4d} {m:22s} {v:+6.2f}%  late routes/inst {g['n_late'].mean():.3f}  overtime min/inst {g['overtime'].mean() / 60:.2f}")

    # ---------------- multi-depot experiment
    md_path = os.path.join(C.RESULTS_DIR, "multidepot.csv")
    if not tag and os.path.exists(md_path):
        md = pd.read_csv(md_path)
        md["key"] = md["config"] + "|D" + md["D"].astype(str)
        out["multidepot"] = {"n_inst": {int(k): int(v) for k, v in md.groupby("n").inst.nunique().items()}}
        P("\n=== multi-depot experiment (realised cost) ===")
        for n in list(sorted(md.n.unique())) + ["all"]:
            g = md if n == "all" else md[md.n == n]
            piv = g.pivot(index="inst", columns="key", values="cost")
            veh = g.pivot(index="inst", columns="key", values="nveh")
            late = g.pivot(index="inst", columns="key", values="n_late")
            km = g.pivot(index="inst", columns="key", values="dist") / 1000.0
            res = {"means": {k: dict(cost=float(piv[k].mean()), nveh=float(veh[k].mean()), late=float(late[k].mean()),
                                     km=float(km[k].mean())) for k in piv.columns}}
            for cand, ref in [("cluster-first|D4", "integrated|D4"), ("integrated|D1", "integrated|D4"),
                              ("integrated|D2", "integrated|D4"), ("integrated|D6", "integrated|D4"),
                              ("integrated-LG|D1", "integrated|D1"), ("integrated-LG|D2", "integrated|D2"),
                              ("integrated-LG|D4", "integrated|D4"), ("integrated-LG|D6", "integrated|D6"),
                              ("integrated-LG|D4", "cluster-first|D4"), ("cluster-first-LG|D4", "integrated-LG|D4"),
                              ("cluster-first-LG|D4", "cluster-first|D4"), ("cluster-first-LG|D4", "integrated|D4"),
                              ("integrated-LG|D1", "integrated-LG|D4"),
                              ("integrated-LG|D2", "integrated-LG|D4"), ("integrated-LG|D6", "integrated-LG|D4")]:
                if cand in piv.columns and ref in piv.columns:
                    s = paired(piv[cand].values, piv[ref].values)
                    res[f"{cand} vs {ref}"] = s
                    P(f"n={str(n):4s} {cand:18s} vs {ref:18s} {s['mean']:+6.2f}% [{s['lo']:+6.2f}, {s['hi']:+6.2f}] p={fmt_p(s['p'])} W/T/L {s['win']}/{s['tie']}/{s['loss']}")
            if n == "all" and "cross_share" in md.columns:
                res["cross_share"] = float(md.loc[md.key == "integrated|D4", "cross_share"].mean())
                P(f"customers not served from their cheapest depot (integrated, D=4): {100 * res['cross_share']:.1f}%")
            for k, v in res["means"].items():
                P(f"n={str(n):4s} {k:20s} cost {v['cost']:8.2f} vehicles {v['nveh']:5.2f} km {v['km']:7.1f} late {v['late']:.2f}")
            out["multidepot"][str(n)] = res
    json.dump(out, open(os.path.join(C.RESULTS_DIR, f"analysis{tag}.json"), "w"), indent=1)
    open(os.path.join(C.RESULTS_DIR, f"tables{tag}.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
