"""Supplementary-material tables of the stronger-baseline experiment (E1).

Reads results_strongbl/analysis_strong.json and frozen_config.json (read only); writes
paper/tables/tab_strong_outcomes.tex  (other outcomes of the primary pairs, n = 50 and 100 pooled)
paper/tables/tab_strong_ls.tex        (effect of TD-LS on each start, per size)
paper/tables/tab_strong_pilot.tex     (validation pilot: aggregation choice and budget verification)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from strongbl.common import OUT_DIR  # noqa: E402

TAB = os.path.join(ROOT, "paper", "tables")
A = json.load(open(os.path.join(OUT_DIR, "analysis_strong.json")))
F = json.load(open(os.path.join(OUT_DIR, "frozen_config.json")))


def stars(p):
    if p is None or p != p:
        return ""
    return "$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""


def m(x):
    return f"${x:+.1f}$"


# ---- outcomes
OUT = [("cost", "Cost"), ("dist", "Distance"), ("dur", "Duration"), ("fuel", r"Fuel, CO$_2$"), ("nveh", "Vehicles")]
PAIRS = [("LG-ACO + TD-LS vs TD-ACO + TD-LS", r"LG-ACO + TD-LS vs.\ TD-ACO + TD-LS"),
         ("LG-ACO + TD-LS vs TD-ACO-CA + TD-LS", r"LG-ACO + TD-LS vs.\ TD-ACO-CA + TD-LS"),
         ("LG-ACO + TD-LS vs PyVRP + TD-LS", r"LG-ACO + TD-LS vs.\ PyVRP + TD-LS")]
L = [r"\begin{tabular}{@{}l" + "c" * len(OUT) + "@{}}", r"\toprule",
     "Comparison & " + " & ".join(h for _, h in OUT) + r" \\", r"\midrule"]
for key, label in PAIRS:
    rows = [A["outcomes"][key][o] for o, _ in OUT]
    L.append(label + " & " + " & ".join(m(r["mean"]) + stars(r["p"]) for r in rows) + r" \\")
    L.append(" & " + " & ".join(r"\scriptsize[" + m(r["lo"]) + ", " + m(r["hi"]) + "]" for r in rows) + r" \\")
    L.append(" & " + " & ".join(r"\scriptsize " + f"{r['win']}/{r['tie']}/{r['loss']}" for r in rows) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", ""]
open(os.path.join(TAB, "tab_strong_outcomes.tex"), "w", encoding="utf-8").write("\n".join(L))

# ---- effect of TD-LS per start
STARTS = ["Greedy NN", "TD-ACO", "TD-ACO-CA", "LG-ACO", "PyVRP"]
sec = {(x["cand"], x["ref"], str(x["n"])): x for x in A["secondary"]}
L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Start & $n=20$ & $n=50$ & $n=100$ \\", r"\midrule"]
for s in STARTS:
    rr = [sec[(s + " + TD-LS", s, n)] for n in ("20", "50", "100")]
    L.append(s + " & " + " & ".join(m(r["mean"]) + r" \scriptsize[" + m(r["lo"]) + ", " + m(r["hi"]) + "]" for r in rr) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", ""]
open(os.path.join(TAB, "tab_strong_ls.tex"), "w", encoding="utf-8").write("\n".join(L))

# ---- pilot: aggregation choice and budget verification
AGG = [("slot0", "dispatch slot"), ("mean8", "first 3.5 h"), ("mean17", "whole shift")]
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
     r"Aggregation & Cost ratio & \multicolumn{3}{c}{CPU ratio PyVRP / LG-ACO + TD-LS} \\",
     r"\cmidrule(lr){3-5}", r" & (+ TD-LS) & $n=20$ & $n=50$ & $n=100$ \\", r"\midrule"]
for a, label in AGG:
    sel = F["selection"][a]
    cell = f"{sel['mean_ratio_ls']:.4f}"
    if a == F["aggregation"]:
        cell = r"\textbf{" + cell + "}"
    L.append(f"{label} & {cell} & " + " & ".join(f"{F['budget_check'][f'{n}_{a}']['ratio_cpu']:.3f}" for n in (20, 50, 100)) + r" \\")
L += [r"\midrule",
      r"Iterations & & " + " & ".join(f"{F['pyvrp_iters'][str(n)]:,}".replace(",", "{,}") for n in (20, 50, 100)) + r" \\",
      r"\bottomrule", r"\end{tabular}", ""]
open(os.path.join(TAB, "tab_strong_pilot.tex"), "w", encoding="utf-8").write("\n".join(L))
print("written tab_strong_outcomes.tex, tab_strong_ls.tex, tab_strong_pilot.tex")
