"""LaTeX tables of the LG-ACO forecast ablation for the supplement (Section S-VIII).

Reads results_lgforecast/analysis.json (written by 27_lg_forecast_analysis.py) and writes
    paper/tables/tab_lgforecast.tex           realized cost, plan error and paired cost differences
    paper/tables/tab_lgforecast_outcomes.tex  paired differences of the other outcomes, sizes pooled
Marks: * p < 0.05, ** p < 0.01, *** p < 0.001 (Wilcoxon, unadjusted), as in the paper.
"""
import json
import os

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = json.load(open(os.path.join(REV, "results_lgforecast", "analysis.json")))
TAB = os.path.join(REV, "paper", "tables")

METHODS = [("LG-ACO (static)", "Static speeds"), ("LG-ACO (profile)", "Historical profile"),
           ("LG-ACO", "TCFMu forecast"), ("LG-ACO (oracle)", "Realized speeds")]
PAIRS = [("TCFMu forecast vs static speeds", "Forecast vs static speeds", "TD-ACO vs Classical ACO"),
         ("TCFMu forecast vs historical profile", "Forecast vs historical profile", "TD-ACO vs TD-ACO (profile)"),
         ("realised speeds vs TCFMu forecast", "Realized speeds vs forecast", "TD-ACO (oracle) vs TD-ACO")]
OUTCOMES = [("cost", "Cost"), ("km", "Distance"), ("hours", "Duration"), ("fuel", "Fuel"),
            ("delay_h", "Delay"), ("slow_share", "Slowed share"), ("kmh", "Mean speed")]


def stars(p):
    if p is None or p != p:
        return ""
    return "$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""


def ci(s):
    return f"${s['mean']:+.1f}$ [${s['lo']:+.1f}$, ${s['hi']:+.1f}$]{stars(s['p'])}"


def wtl(s):
    return f"{s['win']}/{s['tie']}/{s['loss']}"


rows = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Planning information & \multicolumn{3}{c}{$J$ (\pounds)} & Veh.\ $n=100$ & Realized $-$ planned \\",
        r"\cmidrule(lr){2-4}",
        r" & $n=20$ & $n=50$ & $n=100$ & LDV / MDV & cost (\%) \\", r"\midrule"]
for key, name in METHODS:
    m = A["means"][key]
    c = m["cost"]
    rows.append(f"{name} & {c['20']:.1f} & {c['50']:.1f} & {c['100']:.1f} & "
                f"{m['ldv100']:.1f} / {m['mdv100']:.1f} & ${A['plan_err'][key]['all']:+.1f}$ \\\\")
rows += [r"\midrule",
         r"Paired difference (\%) & $n=20$ & $n=50$ & $n=100$ & All (W/T/L) & TD-ACO, all \\", r"\midrule"]
for key, name, _td in PAIRS:
    d = A["cost"][key]
    rows.append(f"{name} & {ci(d['20'])} & {ci(d['50'])} & {ci(d['100'])} & "
                f"{ci(d['all'])} ({wtl(d['all'])}) & {ci(d['td_counterpart_all'])} \\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_lgforecast.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

rows = [r"\begin{tabular}{@{}l" + "c" * len(OUTCOMES) + "@{}}", r"\toprule",
        "Comparison & " + " & ".join(n for _, n in OUTCOMES) + r" \\", r"\midrule"]
for key, name, _td in PAIRS:
    d = A["metrics"][key]
    rows.append(name + " & " + " & ".join(ci(d[k]) for k, _ in OUTCOMES) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_lgforecast_outcomes.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("wrote tab_lgforecast.tex and tab_lgforecast_outcomes.tex")
