"""Write the LaTeX tables of the routing results from results/analysis.json
(and scenarios.csv / scalability.csv when present) into paper/tables/*.tex,
so that no number in a table is typed by hand."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.stats import paired  # noqa: E402

OUT = os.path.join(os.path.dirname(C.RESULTS_DIR), "paper", "tables")
os.makedirs(OUT, exist_ok=True)
NL = " \\\\\n"
MID = "\\midrule\n"


def star(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""


def sgn(x, d=2):
    return f"${x:+.{d}f}$"


def ci(s, d=1):
    return f"${s['mean']:+.{d}f}$ [${s['lo']:+.{d}f}$, ${s['hi']:+.{d}f}$]{star(s['p'])}"


def write(name, text):
    open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n").write(text)
    print("wrote", name)


def tabular(spec, head, body):
    return "\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + MID + body + "\\bottomrule\n\\end{tabular}\n"


# ------------------------------------------------------------------ main benchmark
def tab_main(an):
    order = ["Greedy NN", "Classical ACO", "TD-ACO (profile)", "TD-ACO", "TD-ACO-CA", "LG-ACO", "TD-ACO (oracle)"]
    rows = []
    for n in sorted(an["main"], key=int):
        m = an["main"][n]
        rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{$n={n}$ customers ({an['counts']['per_size'][n]} instances)}}}}" + NL)
        best = min(m[k]["cost"] for k in order if k in m and k != "TD-ACO (oracle)")
        for k in order:
            if k not in m:
                continue
            r = m[k]
            cost = f"{r['cost']:.1f}"
            if abs(r["cost"] - best) < 1e-9:
                cost = "\\textbf{" + cost + "}"
            rows.append(f"{k} & {cost} & {sgn(r['gap_vs_td'], 1)} & {r['km']:.0f} & {r['hours']:.1f} & {r['fuel']:.1f} & "
                        f"{r['co2']:.0f} & {r['n_ldv']:.1f} & {r['n_mdv']:.1f}" + NL)
        rows.append("\\addlinespace[2pt]\n")
    write("tab_main.tex", tabular(
        "@{}lrrrrrrrr@{}",
        "Method & $J$ (\\pounds) & $\\Delta$ (\\%) & Dist. (km) & Dur. (h) & Fuel (L) & CO$_2$ (kg) & LDV & MDV" + NL,
        "".join(rows[:-1])))


# ------------------------------------------------------------------ paired comparisons
def _paired_table(an, rows, name):
    P = an["paired"]
    sizes = ("20", "50", "100", "all")
    body = ""
    for r in rows:
        if r is None:
            if body and not body.endswith(MID):
                body += MID
            continue
        k, lab = r
        if k not in P or not P[k]:
            continue
        body += lab + " & " + " & ".join(ci(P[k][s]) if s in P[k] else "--" for s in sizes) + NL
    if body.endswith(MID):
        body = body[:-len(MID)]
    write(name, tabular("@{}lcccc@{}", "Comparison (first vs.\\ second) & $n=20$ & $n=50$ & $n=100$ & All" + NL, body))


def tab_paired(an):
    _paired_table(an, [
        ("time-dependent forecasts (TD-ACO vs Classical ACO)", "TD-ACO vs.\\ Classical ACO"),
        ("TCFMu vs historical profile (TD-ACO)", "TD-ACO: TCFMu vs.\\ profile forecast"),
        ("perfect information (oracle vs TCFMu, TD-ACO)", "TD-ACO: oracle vs.\\ TCFMu forecast"),
        None,
        ("class-aware rule (TD-ACO-CA vs TD-ACO)", "TD-ACO-CA vs.\\ TD-ACO"),
        ("learned visibility (LG-ACO vs TD-ACO)", "LG-ACO vs.\\ TD-ACO"),
        ("LG-ACO vs class-aware TD-ACO", "LG-ACO vs.\\ TD-ACO-CA"),
        ("full framework (LG-ACO vs Classical ACO)", "LG-ACO vs.\\ Classical ACO"),
        ("LG-ACO (forecast) vs TD-ACO (oracle)", "LG-ACO (forecast) vs.\\ TD-ACO (oracle)"),
    ], "tab_paired.tex")
    _paired_table(an, [
        ("arc corrections only vs TD-ACO", "LG-ACO, arcs only vs.\\ TD-ACO"),
        ("start/end corrections only vs TD-ACO", "LG-ACO, start/end only vs.\\ TD-ACO"),
        None,
        ("coordinates instead of GNN embedding", "Coordinates vs.\\ GNN embedding"),
        ("no node-identity inputs", "No node input vs.\\ GNN embedding"),
        None,
        ("full-strength correction (k=1) vs LG-ACO", "$\\kappa=1$ vs.\\ $\\kappa=0.5$ (LG-ACO)"),
        ("pheromone-aware training", "Trail-aware vs.\\ uniform-trail training"),
        None,
        ("TD-ACO without pheromone", "TD-ACO: no trails vs.\\ trails"),
        ("LG-ACO without pheromone", "LG-ACO: no trails vs.\\ trails"),
        ("k=1: without pheromone", "LG-ACO, $\\kappa=1$: no trails vs.\\ trails"),
        ("learned visibility, no pheromone", "LG-ACO vs.\\ TD-ACO, both without trails"),
    ], "tab_ablation.tex")


# ------------------------------------------------------------------ convergence
def tab_convergence(an):
    order = [("TD-ACO", "TD-ACO"), ("TD-ACO-CA", "TD-ACO-CA"), ("LG-ACO", "LG-ACO"), ("LG-ACO (k=1)", "LG-ACO, $\\kappa=1$"),
             ("TD-ACO no-pheromone", "TD-ACO, no trails"), ("LG-ACO no-pheromone", "LG-ACO, no trails")]
    its = ["1", "5", "10", "25", "50", "100"]
    body = ""
    for n in sorted(an["convergence"], key=int):
        body += f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{$n={n}$}}}}" + NL
        for k, lab in order:
            if k not in an["convergence"][n]:
                continue
            row = an["convergence"][n][k]
            tt = an["time_to_target"].get(f"{n}|0.01|{k}")
            extra = (f"{100 * tt['reached']:.0f} & {tt['iters_median']:.0f}" if tt and tt["reached"] > 0 else
                     ("0 & --" if tt else "-- & --"))
            body += lab + " & " + " & ".join(sgn(row[i], 1) for i in its) + " & " + extra + NL
        body += "\\addlinespace[2pt]\n"
    write("tab_convergence.tex", tabular(
        "@{}lrrrrrrrr@{}",
        " & \\multicolumn{6}{c}{Realized cost after iteration (\\%)} & \\multicolumn{2}{c}{Target}" + NL +
        "\\cmidrule(lr){2-7}\\cmidrule(l){8-9}\n"
        "Method & 1 & 5 & 10 & 25 & 50 & 100 & hit (\\%) & it." + NL,
        body[:-len("\\addlinespace[2pt]\n")]))


# ------------------------------------------------------------------ paired differences of the operational metrics
def tab_info(an):
    PM = an["paired_metrics"]
    cols = [("cost", "Cost"), ("km", "Distance"), ("hours", "Duration"), ("fuel", "Fuel"), ("nveh", "Vehicles"),
            ("delay_h", "Delay"), ("slow_share", "Slow km"), ("kmh", "Speed")]
    rows = [("time-dependent forecasts (TD-ACO vs Classical ACO)", "TD-ACO vs.\\ Classical ACO"),
            ("TCFMu vs historical profile (TD-ACO)", "TCFMu vs.\\ profile (TD-ACO)"),
            ("class-aware rule (TD-ACO-CA vs TD-ACO)", "TD-ACO-CA vs.\\ TD-ACO"),
            ("learned visibility (LG-ACO vs TD-ACO)", "LG-ACO vs.\\ TD-ACO"),
            ("LG-ACO vs class-aware TD-ACO", "LG-ACO vs.\\ TD-ACO-CA")]
    body = ""
    for k, lab in rows:
        if k not in PM:
            continue
        body += lab + " & " + " & ".join(f"${PM[k][c]['mean']:+.1f}${star(PM[k][c]['p'])}" if c in PM[k] else "--" for c, _ in cols) + NL
        body += " & " + " & ".join(f"\\scriptsize[${PM[k][c]['lo']:+.1f}$, ${PM[k][c]['hi']:+.1f}$]" if c in PM[k] else "" for c, _ in cols) + NL
    write("tab_info.tex", tabular("@{}l" + "c" * len(cols) + "@{}", "Comparison & " + " & ".join(lab for _, lab in cols) + NL, body))


# ------------------------------------------------------------------ multi-depot experiment
def tab_multidepot(an):
    if "multidepot" not in an:
        return
    M = an["multidepot"]
    # one row per approach (interval on a second line), so that the table fits one column
    rows = [("integrated|D4", "Integrated, TD-ACO"), ("cluster-first|D4", "Cluster-first, TD-ACO"),
            ("cluster-first-LG|D4", "Cluster-first, LG-ACO"), ("integrated-LG|D4", "Integrated, LG-ACO")]
    sizes = [k for k in ("50", "100") if k in M]
    body = ""
    for key, lab in rows:
        top, low = [lab], [""]
        for n in sizes:
            mm = M[n]["means"]
            top.append(f"{mm[key]['cost']:.1f} ({mm[key]['nveh']:.1f})" if key in mm else "--")
            low.append("")
            # differences relative to integrated TD-ACO, from the paired statistics stored by 12_analysis.py
            s = M[n].get(f"{key} vs integrated|D4")
            if key == "integrated|D4":
                top.append("ref.")
                low.append("")
            elif s is None:
                top.append("--")
                low.append("")
            else:
                top.append(f"${s['mean']:+.1f}${star(s['p'])}")
                low.append(f"\\scriptsize[${s['lo']:+.1f}$, ${s['hi']:+.1f}$]")
        body += " & ".join(top) + NL
        if any(low):
            body += " & ".join(low) + NL
    write("tab_multidepot.tex", tabular(
        "@{}l" + "cc" * len(sizes) + "@{}",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in sizes) + NL +
        "".join(f"\\cmidrule({'lr' if i < len(sizes) - 1 else 'l'}){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(sizes))) + "\n"
        "Planning approach & " + " & ".join("$J$ (veh.) & $\\Delta$ (\\%)" for _ in sizes) + NL, body))
    body = ""
    for n in [k for k in ("50", "100", "all") if k in M]:
        lab = f"$n={n}$" if n != "all" else "All"
        r = M[n]
        body += lab + " & " + " & ".join(ci(r[f"integrated-LG|D{d} vs integrated-LG|D4"]) if f"integrated-LG|D{d} vs integrated-LG|D4" in r else "--"
                                         for d in (1, 2, 6))
        body += " & " + " & ".join(ci(r[f"integrated-LG|D{d} vs integrated|D{d}"]) if f"integrated-LG|D{d} vs integrated|D{d}" in r else "--"
                                   for d in (1, 2, 6)) + NL
    write("tab_depots.tex", tabular(
        "@{}lcccccc@{}",
        " & \\multicolumn{3}{c}{LG-ACO with $D$ depots vs.\\ $D=4$} & \\multicolumn{3}{c}{LG-ACO vs.\\ TD-ACO at the same $D$}" + NL +
        "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
        " & $D=1$ & $D=2$ & $D=6$ & $D=1$ & $D=2$ & $D=6$" + NL, body))


# ------------------------------------------------------------------ operating scenarios
def tab_scenarios():
    p = os.path.join(C.RESULTS_DIR, "scenarios.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    out = {"n_inst": int(df.inst.nunique())}
    # A: tight shift
    a = df[df.scenario == "tight"]
    if len(a):
        body = ""
        piv = a.pivot(index="inst", columns="method", values="cost")
        out["tight_n_inst"] = int(len(piv))
        for m in ["Classical ACO", "TD-ACO (profile)", "TD-ACO", "LG-ACO", "TD-ACO (oracle)"]:
            g = a[a.method == m]
            if g.empty:
                continue
            s = paired(piv[m].values, piv["TD-ACO"].values) if m != "TD-ACO" else None
            late_inst = 100 * (g.n_late > 0).mean()
            out[f"tight|{m}"] = dict(cost=float(g.cost.mean()), nveh=float(g.nveh.mean()), late_routes=float(g.n_late.mean()),
                                     late_inst=float(late_inst), overtime_min=float(g.overtime.mean() / 60),
                                     overtime_max_min=float(g.overtime.max() / 60),
                                     unserved=float((g.n - g.served).mean()), paired=s)
            body += (f"{m} & {g.cost.mean():.1f} & " + (ci(s) if s else "ref.") + f" & {g.nveh.mean():.2f} & {late_inst:.0f} & "
                     f"{g.overtime.mean() / 60:.1f}" + NL)
        write("tab_tight.tex", tabular(
            "@{}lrcrrr@{}",
            "Planning information & $J$ (\\pounds) & $\\Delta$ (\\%) & Veh. & Late (\\%) & Overtime (min)" + NL, body))
    # B: fuel weight
    b = df[df.scenario == "fuel"]
    if len(b):
        body = ""
        base = b[b.c_fuel == 1.4].set_index("inst")
        out["fuel_n_inst"] = int(len(base))
        for cf in sorted(b.c_fuel.unique()):
            g = b[b.c_fuel == cf].set_index("inst").loc[base.index]
            d = {c: paired(g[c].values, base[c].values) for c in ("fuel", "dur", "dist")} if cf != 1.4 else None
            out[f"fuel|{cf:g}"] = dict(fuel=float(g.fuel.mean()), hours=float(g.dur.mean() / 3600), km=float(g.dist.mean() / 1000),
                                       nveh=float(g.nveh.mean()), co2=float(g.co2.mean()), paired=d)
            body += (f"{cf:g} & {g.fuel.mean():.1f} & {g.dur.mean() / 3600:.1f} & {g.dist.mean() / 1000:.0f} & {g.nveh.mean():.2f} & "
                     + (" & ".join(ci(d[c]) for c in ("fuel", "dur")) if d else "ref. & ref.") + NL)
        write("tab_fuelweight.tex", tabular(
            "@{}rrrrrcc@{}",
            "$c_f$ & Fuel (L) & Dur. (h) & Dist. (km) & Veh. & $\\Delta$ fuel (\\%) & $\\Delta$ duration (\\%)" + NL, body))
    # C: five-fold budget
    c = df[df.scenario == "budget"]
    if len(c):
        body = ""
        ref = c[(c.method == "TD-ACO") & (c.iters == 100)].set_index("inst")["cost"]
        out["budget_n_inst"] = int(len(ref))
        for n in sorted(c.n.unique()):
            body += f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{$n={n}$}}}}" + NL
            for m in ["TD-ACO", "TD-ACO-CA", "LG-ACO"]:
                cells = []
                for k in sorted(c.iters.unique()):
                    g = c[(c.method == m) & (c.iters == k) & (c.n == n)].set_index("inst")["cost"]
                    v = float((100 * (g - ref.loc[g.index]) / ref.loc[g.index]).mean())
                    out[f"budget|{n}|{m}|{int(k)}"] = v
                    cells.append(sgn(v, 1))
                body += m + " & " + " & ".join(cells) + NL
        for m in ["TD-ACO", "TD-ACO-CA", "LG-ACO"]:   # pooled paired statistics at the largest budget vs LG-ACO at 100
            lg100 = c[(c.method == "LG-ACO") & (c.iters == 100)].set_index("inst")["cost"]
            g = c[(c.method == m) & (c.iters == c.iters.max())].set_index("inst")["cost"]
            out[f"budget_vs_lg100|{m}"] = paired(g.loc[lg100.index].values, lg100.values)
        its = sorted(int(k) for k in c.iters.unique())
        write("tab_budget.tex", tabular(
            "@{}l" + "r" * len(its) + "@{}",
            "Iterations & " + " & ".join(str(k) for k in its) + NL, body))
    json.dump(out, open(os.path.join(C.RESULTS_DIR, "scenarios_summary.json"), "w"), indent=1)


# ------------------------------------------------------------------ run time
def tab_scal():
    p = os.path.join(C.RESULTS_DIR, "scalability.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df["gain"] = 100 * (df.lg_aco / df.td_aco - 1)
    g = df.groupby("n").mean()
    body = ""
    for n, r in g.iterrows():
        body += (f"{int(n)} & {r.t_tensors:.2f} & {r.t_td_aco:.1f} & {1000 * r.t_infer:.0f} & {r.t_lg_aco:.1f} & {r.veh_td:.1f} & {r.veh_lg:.1f} & "
                 f"{sgn(r.gain, 1)}" + NL)
    write("tab_scal.tex", tabular(
        "@{}rrrrrrrr@{}",
        " & \\multicolumn{4}{c}{Wall-clock time} & \\multicolumn{2}{c}{Vehicles} & " + NL +
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
        "$n$ & Tensors (s) & TD-ACO (s) & Network (ms) & LG-ACO (s) & TD & LG & $\\Delta J$ (\\%)" + NL, body))


if __name__ == "__main__":
    an = json.load(open(os.path.join(C.RESULTS_DIR, "analysis.json")))
    tab_main(an)
    tab_paired(an)
    tab_convergence(an)
    tab_info(an)
    tab_multidepot(an)
    tab_scenarios()
    tab_scal()
