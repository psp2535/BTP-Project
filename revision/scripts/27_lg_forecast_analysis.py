"""Analysis of the LG-ACO forecast ablation (26_lg_forecast_ablation.py).

Same statistics as Table VII of the paper (lgaco.stats.paired): costs are first
averaged over the three colony seeds of an instance, then paired over instances;
95 % percentile-bootstrap interval of the mean relative difference (10,000
resamples) and two-sided Wilcoxon signed-rank test on the paired costs, unadjusted.
The corresponding TD-ACO comparisons of the main benchmark are printed alongside.

Outputs: results_lgforecast/analysis.json and results_lgforecast/report.md
"""
import json
import os
import sys

import pandas as pd

REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REV)
from lgaco.stats import fmt_p, paired  # noqa: E402

OUT = os.path.join(REV, "results_lgforecast")
PAIRS = [  # (candidate, reference, label, TD-ACO counterpart in the main benchmark)
    ("LG-ACO", "LG-ACO (static)", "TCFMu forecast vs static speeds", ("TD-ACO", "Classical ACO")),
    ("LG-ACO", "LG-ACO (profile)", "TCFMu forecast vs historical profile", ("TD-ACO", "TD-ACO (profile)")),
    ("LG-ACO (oracle)", "LG-ACO", "realised speeds vs TCFMu forecast", ("TD-ACO (oracle)", "TD-ACO")),
]
METRICS = ["cost", "km", "hours", "fuel", "nveh", "delay_h", "slow_share", "kmh"]


def prep(df):
    df = df.copy()
    df["km"] = df["dist"] / 1000.0
    df["hours"] = df["dur"] / 3600.0
    df["delay_h"] = (df["travel"] - df["ff_time"]) / 3600.0
    df["slow_share"] = 100.0 * (df["dist_cong"] + df["dist_mod"]) / df["dist"]
    df["kmh"] = df["dist"] / df["travel"] * 3.6
    df["plan_err"] = 100.0 * (df["cost"] - df["plan_cost"]) / df["plan_cost"]
    num = METRICS + ["plan_cost", "plan_err", "n_late", "overtime", "served", "n_ldv", "n_mdv"]
    return df.groupby(["inst", "n", "method"])[num].mean().reset_index()


def main():
    lg = prep(pd.read_csv(os.path.join(OUT, "lg_forecast.csv")))
    bench = prep(pd.read_csv(os.path.join(REV, "results", "benchmark.csv")))
    out, L = {"cost": {}, "metrics": {}, "means": {}, "plan_err": {}}, []
    P = lambda *a: L.append(" ".join(str(x) for x in a))  # noqa: E731

    P("# LG-ACO with four levels of traffic information\n")
    P(f"Runs: {len(pd.read_csv(os.path.join(OUT, 'lg_forecast.csv')))}; instances per method: "
      f"{lg[lg.method == 'LG-ACO'].shape[0]}. Statistics as in Table VII (seed-averaged, paired over instances, "
      "bootstrap 95 % interval, Wilcoxon, unadjusted).\n")

    P("## Mean realised cost (GBP) and vehicles\n")
    P("| Method | n = 20 | n = 50 | n = 100 | vehicles n = 100 (LDV / MDV) | late routes (all) |")
    P("|---|---|---|---|---|---|")
    for m in ["LG-ACO (static)", "LG-ACO (profile)", "LG-ACO", "LG-ACO (oracle)"]:
        g = lg[lg.method == m]
        c = {int(n): float(x) for n, x in g.groupby("n")["cost"].mean().items()}
        g100 = g[g.n == 100]
        out["means"][m] = dict(cost=c, ldv100=float(g100.n_ldv.mean()), mdv100=float(g100.n_mdv.mean()),
                               late=float(g.n_late.sum()), served_all=bool((g.served == g.n).all()))
        nan = float("nan")
        P(f"| {m} | {c.get(20, nan):.1f} | {c.get(50, nan):.1f} | {c.get(100, nan):.1f} | {g100.n_ldv.mean():.1f} / {g100.n_mdv.mean():.1f} | "
          f"{g.n_late.mean() * len(g):.2f} (mean per instance {g.n_late.mean():.3f}) |")

    P("\n## Paired differences in realised cost (%), first vs second; TD-ACO counterpart for comparison\n")
    P("| Comparison | n = 20 | n = 50 | n = 100 | All | TD-ACO counterpart (All) |")
    P("|---|---|---|---|---|---|")
    for cand, ref, label, (tc, tr) in PAIRS:
        out["cost"][label] = {}
        cells = []
        for n in [20, 50, 100, "all"]:
            g = lg if n == "all" else lg[lg.n == n]
            if g.empty:
                cells.append("n/a")
                continue
            piv = g.pivot(index="inst", columns="method", values="cost")
            s = paired(piv[cand].values, piv[ref].values)
            out["cost"][label][str(n)] = s
            cells.append(f"{s['mean']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}] p={fmt_p(s['p'])} ({s['win']}/{s['tie']}/{s['loss']})")
        pb = bench.pivot(index="inst", columns="method", values="cost")
        st = paired(pb[tc].values, pb[tr].values)
        out["cost"][label]["td_counterpart_all"] = st
        P(f"| {label} | " + " | ".join(cells) + f" | {st['mean']:+.1f} [{st['lo']:+.1f}, {st['hi']:+.1f}] p={fmt_p(st['p'])} |")

    P("\n## Paired differences per outcome, pooled over sizes (%)\n")
    P("| Comparison | " + " | ".join(METRICS) + " |")
    P("|---|" + "---|" * len(METRICS))
    for cand, ref, label, _ in PAIRS:
        out["metrics"][label] = {}
        cells = []
        for c in METRICS:
            piv = lg.pivot(index="inst", columns="method", values=c)
            ok = piv[ref].abs() > 1e-9
            s = paired(piv[cand][ok].values, piv[ref][ok].values)
            out["metrics"][label][c] = s
            cells.append(f"{s['mean']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}] p={fmt_p(s['p'])}")
        P(f"| {label} | " + " | ".join(cells) + " |")

    P("\n## Realised minus planned cost (% of planned cost), mean over instances\n")
    P("| Method | n = 20 | n = 50 | n = 100 | All |")
    P("|---|---|---|---|---|")
    for m in ["LG-ACO (static)", "LG-ACO (profile)", "LG-ACO", "LG-ACO (oracle)"]:
        g = lg[lg.method == m]
        v = {str(int(n)): float(x) for n, x in g.groupby("n")["plan_err"].mean().items()}
        v["all"] = float(g.plan_err.mean())
        out["plan_err"][m] = v
        nan = float("nan")
        P(f"| {m} | {v.get('20', nan):+.2f} | {v.get('50', nan):+.2f} | {v.get('100', nan):+.2f} | {v['all']:+.2f} |")

    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
