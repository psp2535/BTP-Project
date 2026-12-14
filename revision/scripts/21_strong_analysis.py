"""Statistical analysis of the stronger-baseline experiment (written before the test run).

Unit of analysis: the test instance (30 per size).  Seeds are NOT treated as
independent observations:

* point estimate: for every instance and method the outcome is averaged over its
  seeds (colony or PyVRP seeds; deterministic methods have one), then the paired
  relative difference d_i = 100 (a_i - b_i) / b_i is averaged over instances;
* 95 % interval: two-stage (hierarchical) percentile bootstrap, 10,000 resamples:
  instances are resampled with replacement and, within every resampled instance,
  the seeds of each method are resampled with replacement before averaging - so
  the interval contains both instance and seed variability;
* test: two-sided Wilcoxon signed-rank test on the instance-level relative
  differences d_i (the same scale as the interval);
* multiplicity: Holm correction over the six predeclared primary comparisons
  (H1 LG-ACO + TD-LS vs TD-ACO + TD-LS, H2 vs TD-ACO-CA + TD-LS, H3 vs PyVRP + TD-LS;
  each for n = 50 and n = 100); all other comparisons are reported unadjusted and
  labelled secondary;
* sensitivity: scenario-cluster bootstrap (the 10 dispatch scenarios resampled with
  replacement, all instances of a drawn scenario kept);
* seed variability: mean within-instance coefficient of variation per method.

Primary endpoint: realised cost.  Secondary: planning cost, distance, duration,
estimated fuel, estimated CO2, vehicles, late routes, run time.

Reads results_strongbl/strong.csv; writes results_strongbl/analysis_strong.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strongbl.common import OUT_DIR  # noqa: E402

N_BOOT = 10000
REF = "LG-ACO + TD-LS"
PRIMARY = [("H1", "TD-ACO + TD-LS"), ("H2", "TD-ACO-CA + TD-LS"), ("H3", "PyVRP + TD-LS")]
PRIMARY_SIZES = (50, 100)
SECONDARY = [  # (candidate, reference)
    ("LG-ACO", "PyVRP + TD-LS"), ("LG-ACO", "PyVRP"), ("LG-ACO + TD-LS", "PyVRP long + TD-LS"),
    ("PyVRP + TD-LS", "PyVRP long + TD-LS"), ("LG-ACO + TD-LS", "Greedy NN + TD-LS"),
    ("LG-ACO + TD-LS", "LG-ACO"), ("TD-ACO + TD-LS", "TD-ACO"), ("TD-ACO-CA + TD-LS", "TD-ACO-CA"),
    ("PyVRP + TD-LS", "PyVRP"), ("Greedy NN + TD-LS", "Greedy NN"), ("LG-ACO", "TD-ACO"),
]
OUTCOMES = ("cost", "plan_cost", "dist", "dur", "fuel", "co2", "nveh", "n_late", "t_total", "c_total")


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def _seed_arrays(df, method, outcome, insts):
    g = df[df.method == method].groupby("inst")[outcome].apply(lambda s: s.to_numpy(dtype=float))
    return [g.get(i, np.array([np.nan])) for i in insts]


def compare(df, cand, ref, outcome="cost", seed=0, clusters=None):
    """cand vs ref (lower is better); relative difference of cand to ref in percent."""
    insts = sorted(set(df[df.method == cand].inst) & set(df[df.method == ref].inst))
    A = _seed_arrays(df, cand, outcome, insts)
    B = _seed_arrays(df, ref, outcome, insts)
    a = np.array([x.mean() for x in A])
    b = np.array([x.mean() for x in B])
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
    n_missing = int((~ok).sum())
    insts = [i for i, o in zip(insts, ok) if o]
    A = [x for x, o in zip(A, ok) if o]
    B = [x for x, o in zip(B, ok) if o]
    a, b = a[ok], b[ok]
    d = 100.0 * (a - b) / b
    rng = np.random.default_rng(seed)
    m = len(d)
    boot = np.empty(N_BOOT)
    for r in range(N_BOOT):
        idx = rng.integers(0, m, size=m)
        aa = np.array([A[i][rng.integers(0, len(A[i]), size=len(A[i]))].mean() for i in idx])
        bb = np.array([B[i][rng.integers(0, len(B[i]), size=len(B[i]))].mean() for i in idx])
        boot[r] = np.mean(100.0 * (aa - bb) / bb)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nz = np.abs(d) > 1e-12
    p = float(wilcoxon(d[nz]).pvalue) if nz.sum() >= 6 else float("nan")
    out = dict(n_inst=m, missing=n_missing, mean=float(d.mean()), median=float(np.median(d)), lo=float(lo), hi=float(hi),
               p=p, win=int((d < -1e-9).sum()), tie=int((~nz).sum()), loss=int((d > 1e-9).sum()),
               mean_cand=float(a.mean()), mean_ref=float(b.mean()))
    if clusters is not None:
        cl = np.array([clusters[i] for i in insts])
        labels = np.unique(cl)
        bc = np.empty(N_BOOT)
        for r in range(N_BOOT):
            pick = rng.choice(labels, size=len(labels), replace=True)
            sel = np.concatenate([np.nonzero(cl == c)[0] for c in pick])
            bc[r] = d[sel].mean()
        out["lo_cluster"], out["hi_cluster"] = (float(x) for x in np.percentile(bc, [2.5, 97.5]))
    return out


def main():
    df = pd.read_csv(os.path.join(OUT_DIR, "strong.csv"))
    clusters = {r.inst: f"{r.day}_{r.period}" for r in df[["inst", "day", "period"]].drop_duplicates().itertuples()}
    res = dict(n_rows=int(len(df)), instances={int(n): int(g.inst.nunique()) for n, g in df.groupby("n")})
    # feasibility and summary per method and size
    summ = {}
    for (n, m), g in df.groupby(["n", "method"]):
        inst_mean = g.groupby("inst")[[c for c in OUTCOMES if c in g]].mean()
        cv = g.groupby("inst").cost.agg(lambda s: s.std(ddof=1) / s.mean() if len(s) > 1 else np.nan)
        summ[f"{n}|{m}"] = dict(
            rows=int(len(g)), plan_feasible_share=float(g.plan_feasible.mean()),
            served_all_share=float((g.served == n).mean()) if "served" in g else None,
            late_routes_total=float(g.n_late.sum()) if "n_late" in g else None,
            **{f"mean_{c}": float(inst_mean[c].mean()) for c in inst_mean.columns},
            median_t_total=float(g.t_total.median()), median_c_total=float(g.c_total.median()),
            median_t_search=float(g.t_search.median()),
            median_t_ls=float(g.t_ls.median()) if "t_ls" in g and g.t_ls.notna().any() else 0.0,
            median_t_infer=float(g.t_infer.median()) if "t_infer" in g and g.t_infer.notna().any() else 0.0,
            median_t_tensors=float(g.t_tensors.median()), seed_cv_mean=float(cv.mean()) if cv.notna().any() else None)
    res["summary"] = summ
    # primary comparisons with Holm
    prim = []
    for h, ref in PRIMARY:
        for n in PRIMARY_SIZES:
            s = compare(df[df.n == n], REF, ref, "cost", clusters=clusters)
            prim.append(dict(hyp=h, n=n, cand=REF, ref=ref, **s))
    adj = holm([x["p"] for x in prim])
    for x, a in zip(prim, adj):
        x["p_holm"] = float(a)
    res["primary"] = prim
    # the same comparisons at n = 20 and pooled (secondary, unadjusted)
    sec = []
    for _, ref in PRIMARY:
        for n in (20, "all"):
            sub = df if n == "all" else df[df.n == n]
            sec.append(dict(n=n, cand=REF, ref=ref, **compare(sub, REF, ref, "cost", clusters=clusters)))
    for cand, ref in SECONDARY:
        for n in (20, 50, 100):
            sec.append(dict(n=n, cand=cand, ref=ref, **compare(df[df.n == n], cand, ref, "cost", clusters=clusters)))
    res["secondary"] = sec
    # per-outcome paired differences (pooled n = 50, 100) for the primary pairs
    big = df[df.n.isin(PRIMARY_SIZES)]
    res["outcomes"] = {f"{REF} vs {ref}": {o: compare(big, REF, ref, o) for o in
                                             ("cost", "dist", "dur", "fuel", "co2", "nveh", "n_late")}
                       for _, ref in PRIMARY}
    json.dump(res, open(os.path.join(OUT_DIR, "analysis_strong.json"), "w"), indent=1, default=float)
    print("written analysis_strong.json")
    for x in prim:
        print(f"{x['hyp']} n={x['n']}: {x['cand']} vs {x['ref']}: {x['mean']:+.2f} % [{x['lo']:+.2f}, {x['hi']:+.2f}]"
              f" p={x['p']:.4g} Holm={x['p_holm']:.4g} W/T/L {x['win']}/{x['tie']}/{x['loss']}")


if __name__ == "__main__":
    main()
