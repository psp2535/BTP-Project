"""Numbers for the manuscript claim audit (reads results_strongbl/strong.csv only; changes nothing).

Every comparison uses the paper's own statistic (lgaco.stats.paired: instance-level seed means,
relative difference 100 (a - b) / b, 95 % percentile bootstrap over instances, two-sided Wilcoxon
on the paired values).  Outcome columns of strong.csv: cost (realized, GBP), dist (m), dur (s),
fuel (L, estimate), co2 (kg, estimate), nveh, n_late, fixed (GBP).
Writes results_strongbl/claim_audit_numbers.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.stats import paired  # noqa: E402
from strongbl.common import OUT_DIR  # noqa: E402

df = pd.read_csv(os.path.join(OUT_DIR, "strong.csv"))
OUT = {}


def inst_means(method, col, n=None):
    g = df[df.method == method]
    if n is not None:
        g = g[g.n == n]
    return g.groupby("inst")[col].mean()


def cmp(a, b, col="cost", sizes=(20, 50, 100, "all")):
    res = {}
    for n in sizes:
        A = inst_means(a, col, None if n == "all" else n)
        B = inst_means(b, col, None if n == "all" else n)
        idx = A.index.intersection(B.index)
        res[str(n)] = paired(A.loc[idx].values, B.loc[idx].values)
    return res


pairs = [
    # claims of the paper (ACO family, no local search) - reproduction
    ("LG-ACO", "TD-ACO"), ("LG-ACO", "TD-ACO-CA"), ("TD-ACO-CA", "TD-ACO"), ("TD-ACO", "Greedy NN"),
    # with the common local search
    ("LG-ACO + TD-LS", "TD-ACO + TD-LS"), ("LG-ACO + TD-LS", "TD-ACO-CA + TD-LS"), ("LG-ACO + TD-LS", "PyVRP + TD-LS"),
    ("LG-ACO + TD-LS", "Greedy NN + TD-LS"), ("LG-ACO + TD-LS", "PyVRP"),
    # external solver without local search
    ("LG-ACO", "PyVRP"), ("TD-ACO-CA", "PyVRP"), ("TD-ACO", "PyVRP"),
    # greedy + local search against the colonies without local search
    ("Greedy NN + TD-LS", "TD-ACO"), ("Greedy NN + TD-LS", "LG-ACO"),
    # PyVRP budget
    ("PyVRP + TD-LS", "PyVRP long + TD-LS"),
]
for a, b in pairs:
    for col in ("cost", "dist", "dur", "fuel", "co2", "nveh"):
        OUT[f"{a} vs {b} | {col}"] = cmp(a, b, col)

# means per method and size (instance means of seed means)
means = {}
for (n, m), g in df.groupby(["n", "method"]):
    im = g.groupby("inst")[["cost", "plan_cost", "dist", "dur", "fuel", "co2", "nveh", "n_ldv", "n_mdv", "fixed"]].mean()
    means[f"{n}|{m}"] = dict(cost=im.cost.mean(), dist_km=im.dist.mean() / 1000, dur_h=im.dur.mean() / 3600,
                             fuel=im.fuel.mean(), co2=im.co2.mean(), nveh=im.nveh.mean(), n_ldv=im.n_ldv.mean(),
                             n_mdv=im.n_mdv.mean(), fixed=im.fixed.mean(), driver=im.dur.mean() * C.C_DRIVER,
                             fuel_cost=im.fuel.mean() * C.C_FUEL, late_total=int(g.n_late.sum()), runs=len(g),
                             feasible=int(g.plan_feasible.sum()), served_all=int((g.served == n).sum()))
OUT["means"] = means

# ratio of means (as used for "19 % less fuel for n = 100" in the paper)
OUT["ratio_of_means_fuel_LG_vs_TD_n100"] = means["100|LG-ACO"]["fuel"] / means["100|TD-ACO"]["fuel"] - 1
# saving decomposition LG-ACO vs TD-ACO, n = 100 (paper: 145 = 46 fixed + 50 driver + 49 fuel)
a, b = means["100|LG-ACO"], means["100|TD-ACO"]
OUT["saving_n100"] = dict(total=b["cost"] - a["cost"], fixed=b["fixed"] - a["fixed"], driver=b["driver"] - a["driver"],
                          fuel=b["fuel_cost"] - a["fuel_cost"])
# seed CV range of the colonies without local search (paper: 0.6-2.5 %)
cv = {}
for (n, m), g in df[df.method.isin(["TD-ACO", "TD-ACO-CA", "LG-ACO"])].groupby(["n", "method"]):
    cv[f"{n}|{m}"] = float(g.groupby("inst").cost.agg(lambda s: s.std(ddof=1) / s.mean() * 100).mean())
OUT["seed_cv_pct"] = cv

json.dump(OUT, open(os.path.join(OUT_DIR, "claim_audit_numbers.json"), "w"), indent=1, default=float)
print("written claim_audit_numbers.json")
for k in ("LG-ACO vs TD-ACO | cost", "LG-ACO vs TD-ACO-CA | cost", "TD-ACO-CA vs TD-ACO | cost", "TD-ACO vs Greedy NN | cost",
          "LG-ACO vs PyVRP | cost", "TD-ACO-CA vs PyVRP | cost", "Greedy NN + TD-LS vs TD-ACO | cost",
          "Greedy NN + TD-LS vs LG-ACO | cost"):
    print(k, {n: (round(v["mean"], 2), round(v["lo"], 2), round(v["hi"], 2), f"{v['win']}/{v['tie']}/{v['loss']}")
              for n, v in OUT[k].items()})
for col in ("dist", "dur", "fuel", "co2", "nveh"):
    for k in (f"LG-ACO + TD-LS vs PyVRP + TD-LS | {col}", f"LG-ACO vs PyVRP | {col}", f"LG-ACO vs TD-ACO | {col}",
              f"LG-ACO vs TD-ACO-CA | {col}"):
        print(k, {n: (round(v["mean"], 2), round(v["lo"], 2), round(v["hi"], 2)) for n, v in OUT[k].items()})
print("saving n100", {k: round(v, 1) for k, v in OUT["saving_n100"].items()})
print("fuel ratio of means n100", round(OUT["ratio_of_means_fuel_LG_vs_TD_n100"] * 100, 1))
print("seed CV", {k: round(v, 2) for k, v in cv.items()})
