"""LaTeX tables of the stronger-baseline experiment (E1) for the manuscript.

Reads results_strongbl/strong.csv and analysis_strong.json (read only); writes
paper/tables/tab_strong.tex, paper/tables/tab_strong_paired.tex and
results_strongbl/strong_tables.json (every number in the two tables).

Statistics are those of scripts/21_strong_analysis.py (two-stage bootstrap over
instances and seeds, Wilcoxon on instance-level relative differences, Holm over
the six primary comparisons H1-H3 x n = 50, 100).  Comparisons that are also in
analysis_strong.json are recomputed with the same function and seed and checked
for equality.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from strongbl.common import OUT_DIR  # noqa: E402

spec = importlib.util.spec_from_file_location("strong_analysis", os.path.join(HERE, "21_strong_analysis.py"))
SA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SA)

TAB_DIR = os.path.join(ROOT, "paper", "tables")
df = pd.read_csv(os.path.join(OUT_DIR, "strong.csv"))
A = json.load(open(os.path.join(OUT_DIR, "analysis_strong.json")))
SIZES = (20, 50, 100)

ROWS = [  # (label, candidate, reference, hypothesis or None)
    ("H1: LG-ACO + TD-LS vs.\\ TD-ACO + TD-LS", "LG-ACO + TD-LS", "TD-ACO + TD-LS", "H1"),
    ("H2: LG-ACO + TD-LS vs.\\ TD-ACO-CA + TD-LS", "LG-ACO + TD-LS", "TD-ACO-CA + TD-LS", "H2"),
    ("H3: LG-ACO + TD-LS vs.\\ PyVRP + TD-LS", "LG-ACO + TD-LS", "PyVRP + TD-LS", "H3"),
    ("LG-ACO + TD-LS vs.\\ PyVRP (no TD-LS)", "LG-ACO + TD-LS", "PyVRP", None),
    ("LG-ACO + TD-LS vs.\\ PyVRP long + TD-LS", "LG-ACO + TD-LS", "PyVRP long + TD-LS", None),
    ("LG-ACO vs.\\ PyVRP (both without TD-LS)", "LG-ACO", "PyVRP", None),
    ("Greedy NN + TD-LS vs.\\ TD-ACO", "Greedy NN + TD-LS", "TD-ACO", None),
]


def known(cand, ref, n):
    for x in A["primary"] + A["secondary"]:
        if x["cand"] == cand and x["ref"] == ref and str(x["n"]) == str(n):
            return x
    return None


res = {}
for label, cand, ref, hyp in ROWS:
    for n in SIZES + ("all",):
        sub = df if n == "all" else df[df.n == n]
        r = SA.compare(sub, cand, ref)
        k = known(cand, ref, n)
        if k is not None:
            for f in ("mean", "lo", "hi", "p", "win", "tie", "loss"):
                a, b = r[f], k[f]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9, (cand, ref, n, f, a, b)
            if "p_holm" in k:
                r["p_holm"] = k["p_holm"]
        r["hyp"] = hyp
        res[f"{cand} | {ref} | {n}"] = r


def stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "^{***}" if p < 0.001 else "^{**}" if p < 0.01 else "^{*}" if p < 0.05 else ""


def num(x):
    return f"{x:+.1f}".replace("-", "$-$", 1) if x < 0 else f"{x:+.1f}"


def cell(r):
    p = r.get("p_holm", r["p"])
    mark = stars(p)
    mean = f"{r['mean']:+.1f}"
    lo, hi = f"{r['lo']:+.1f}", f"{r['hi']:+.1f}"
    s = f"${mean}$ [${lo}$, ${hi}$]"
    if mark:
        s += f"$" + mark + "$"
    if "p_holm" in r:
        s += "$^{\\dagger}$"
    return s


lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Comparison (first vs.\ second) & $n=20$ & $n=50$ & $n=100$ & All \\", r"\midrule"]
for i, (label, cand, ref, hyp) in enumerate(ROWS):
    if i == 3 or i == 6:
        lines.append(r"\midrule")
    rr = [res[f"{cand} | {ref} | {n}"] for n in SIZES + ("all",)]
    lines.append(label + " & " + " & ".join(cell(r) for r in rr) + r" \\")
    lines.append(" & " + " & ".join(r"\scriptsize " + f"{r['win']}/{r['tie']}/{r['loss']}" for r in rr) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", ""]
open(os.path.join(TAB_DIR, "tab_strong_paired.tex"), "w", encoding="utf-8").write("\n".join(lines))

# ---- means and CPU times
METHODS = ["Greedy NN + TD-LS", "TD-ACO", "TD-ACO + TD-LS", "TD-ACO-CA", "TD-ACO-CA + TD-LS", "LG-ACO",
           "LG-ACO + TD-LS", "PyVRP", "PyVRP + TD-LS", "PyVRP long + TD-LS"]
means = {}
for m in METHODS:
    for n in SIZES:
        g = df[(df.method == m) & (df.n == n)]
        im = g.groupby("inst").cost.mean()
        means[f"{m} | {n}"] = dict(cost=float(im.mean()), cpu=float(g.c_total.median()), runs=int(len(g)),
                                  n_ldv=float(g.groupby("inst").n_ldv.mean().mean()),
                                  n_mdv=float(g.groupby("inst").n_mdv.mean().mean()))
lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{$n=20$} & \multicolumn{2}{c}{$n=50$} & \multicolumn{2}{c}{$n=100$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Method & Cost & CPU & Cost & CPU & Cost & CPU \\", r"\midrule"]
for m in METHODS:
    if m in ("TD-ACO", "PyVRP"):
        lines.append(r"\midrule")
    best = {n: min(round(means[f"{x} | {n}"]["cost"], 1) for x in METHODS) for n in SIZES}   # bold every value equal to the best as printed
    cells = []
    for n in SIZES:
        v = means[f"{m} | {n}"]
        c = f"{v['cost']:.1f}"
        if round(v["cost"], 1) == best[n]:
            c = r"\textbf{" + c + "}"
        cells += [c, f"{v['cpu']:.1f}"]
    lines.append(m + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", ""]
open(os.path.join(TAB_DIR, "tab_strong.tex"), "w", encoding="utf-8").write("\n".join(lines))

json.dump(dict(paired=res, means=means), open(os.path.join(OUT_DIR, "strong_tables.json"), "w"), indent=1, default=float)
print("written tab_strong.tex, tab_strong_paired.tex, strong_tables.json")
for k, r in res.items():
    print(f"{k:55s} {r['mean']:+6.2f} [{r['lo']:+6.2f}, {r['hi']:+6.2f}] p={r['p']:.2g} holm={r.get('p_holm', float('nan')):.2g} "
          f"{r['win']}/{r['tie']}/{r['loss']}")
