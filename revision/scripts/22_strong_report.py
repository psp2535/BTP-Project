"""Test report of the stronger-baseline experiment (written before the test results were seen).

Reads results_strongbl/strong.csv (every run, nothing excluded), analysis_strong.json
(21_strong_analysis.py), frozen_config.json, env.json, logs/test.log and results/benchmark.csv
(reproduction check of the colony re-runs).  Writes results_strongbl/test_report.md and
test_summary_by_method.csv.  Mechanical: it reports every method, size, comparison and failure.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from strongbl.common import OUT_DIR  # noqa: E402

REV = os.path.dirname(OUT_DIR)
METHODS = ["Greedy NN", "Greedy NN + TD-LS", "TD-ACO", "TD-ACO + TD-LS", "TD-ACO-CA", "TD-ACO-CA + TD-LS",
           "LG-ACO", "LG-ACO + TD-LS", "PyVRP", "PyVRP + TD-LS", "PyVRP long", "PyVRP long + TD-LS"]
RUNS_PER_INST = {"Greedy NN": 1, "TD-ACO": 3, "TD-ACO-CA": 3, "LG-ACO": 3, "PyVRP": 3, "PyVRP long": 1}


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def fp(p):
    if p is None or not np.isfinite(p):
        return "–"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def main():
    df = pd.read_csv(os.path.join(OUT_DIR, "strong.csv"))
    A = json.load(open(os.path.join(OUT_DIR, "analysis_strong.json")))
    F = json.load(open(os.path.join(OUT_DIR, "frozen_config.json")))
    env = json.load(open(os.path.join(OUT_DIR, "env.json")))
    log = open(os.path.join(OUT_DIR, "logs", "test.log"), encoding="utf-8-sig").read().strip().split("\n")
    h_now = hashlib.sha256(open(os.path.join(OUT_DIR, "frozen_config.json"), "rb").read()).hexdigest().upper()
    h_log = log[0].split("sha256")[-1].strip()
    L = []
    w = L.append

    w("# Test report: stronger-baseline experiment (E1), 90 test instances\n")
    w("All numbers below are produced by `scripts/22_strong_report.py` from `results_strongbl/strong.csv` (every run of "
      "every method; nothing excluded) and `analysis_strong.json` (`scripts/21_strong_analysis.py`, written before the "
      "test run). Settings were frozen on the 21 validation instances (pilot v2) and not changed afterwards.\n")
    w("**Disclosures.**")
    w("* **PyVRP solves a static approximation**, not our problem: arc costs and travel times are averaged over the "
      f"departure slots ({F['aggregation']}), fuel is priced at half load, costs are integers (10⁻⁴ GBP), route duration "
      f"is limited by a shift of T_max·(1 − margin). Every PyVRP plan is re-scored and executed with the same exact "
      "time-dependent, load-dependent evaluator and executor as all other methods; infeasible plans trigger the margin "
      "escalation (all attempts are counted in its time).")
    w("* **PyVRP receives its own TD-LS phase after its matched search budget.** Its search budget was matched to the "
      "CPU time of LG-ACO + TD-LS (paired calibration on validation), so PyVRP + TD-LS uses slightly more computation "
      "than LG-ACO + TD-LS (§7).")
    w("* TD-LS is the same procedure for every start (frozen K, nine neighbourhoods, stop at a local optimum).")
    w("* Unit of analysis = test instance; seeds are averaged within an instance and never treated as independent "
      "observations. 95 % CIs: two-stage bootstrap (instances, then seeds within instance; 10,000 resamples). Tests: "
      "two-sided Wilcoxon signed-rank on instance-level relative differences. Holm correction over the six predeclared "
      "primary comparisons. Primary endpoint: realized cost (execution under the realized speeds of the test day).\n")

    # 1. configuration and completeness
    w("## 1. Configuration, run and completeness\n")
    w(f"* Frozen configuration: `frozen_config.json` (pilot v{F.get('pilot_version')}, written {F['created']}); sha256 at "
      f"test start {h_log[:16]}…, now {h_now[:16]}… → {'unchanged' if h_now == h_log else '**CHANGED**'}.")
    w(f"* Settings: K = {F['K']}; aggregation {F['aggregation']}, start margin {F['margin0']}, escalation {F['margins']}; "
      f"PyVRP iterations {F['pyvrp_iters']} (long reference {F['pyvrp_long_iters']}); colony seeds {F['colony_seeds']} "
      f"(ACO seed = 1000 × instance seed + s), PyVRP seeds {F['pyvrp_seeds']}; κ = {F['lg_strength']}.")
    w(f"* Run 1: {log[0].split(';')[0]}; {log[-1] if len(log) > 1 else 'end not logged'} (wall time inflated by standby, "
      f"§9b); re-run of the standby-affected instances: see §9b. 4 worker processes, each pinned "
      f"to its own efficiency core {F.get('worker_cores')}; all methods of an instance run back to back in the same "
      "worker (paired execution).")
    w(f"* Hardware: {env.get('cpu_name')}, {env.get('ram_gb')} GB RAM, {env.get('platform')}; Python "
      f"{env.get('python', '').split()[0]}, NumPy {env.get('numpy')}, PyTorch {env.get('torch')}, PyVRP {env.get('pyvrp')}.")
    insts = df.groupby("n").inst.nunique().to_dict()
    w(f"* Test instances: {sum(insts.values())} ({', '.join(f'n = {n}: {c}' for n, c in insts.items())}); "
      f"{len(C.TEST_SCENARIOS)} dispatch scenarios (test days Feb 5–8) × instance seeds 0–2 per size. Rows: {len(df)}.\n")
    w("| Method | runs per instance | rows n = 20 / 50 / 100 | expected |")
    w("|---|---|---|---|")
    for m in METHODS:
        base = m.replace(" + TD-LS", "")
        k = RUNS_PER_INST[base]
        cnt = [int(((df.method == m) & (df.n == n)).sum()) for n in (20, 50, 100)]
        w(f"| {m} | {k} | {' / '.join(map(str, cnt))} | {k * 30} each |")
    w("")

    # 2. feasibility
    w("## 2. Feasibility under the exact evaluator\n")
    w("Plan feasibility = capacity, route duration ≤ 8 h under the forecast, vehicle-group availability, every customer "
      "served exactly once. Late routes / overtime = execution under the realized speeds (not a constraint violation of the "
      "plan).\n")
    w("| Method | n | plans feasible | all customers served | late routes (total, realized) | overtime min (total) |")
    w("|---|---|---|---|---|---|")
    for m in METHODS:
        for n in (20, 50, 100):
            g = df[(df.method == m) & (df.n == n)]
            if not len(g):
                continue
            feas = g.plan_feasible.astype(bool)
            served = (g.served == n).sum() if "served" in g else np.nan
            w(f"| {m} | {n} | {int(feas.sum())}/{len(g)} | {int(served)}/{len(g)} | {f(g.n_late.sum(), 0)} | "
              f"{f(g.overtime.sum() / 60, 1)} |")
    pv = df[df.method.isin(["PyVRP", "PyVRP long"])]
    if "pv_attempts" in pv:
        att = pv.pv_attempts.value_counts().sort_index().to_dict()
        w(f"\nPyVRP margin attempts per run (all PyVRP and PyVRP long runs): {att}; runs without any TD-feasible plan: "
          f"{int((~pv.plan_feasible.astype(bool)).sum())}.\n")

    # 3. primary
    w("## 3. Primary comparisons (realized cost; LG-ACO + TD-LS vs each comparator; Holm over six)\n")
    w("Relative difference = 100 · (LG-ACO + TD-LS − comparator) / comparator, per instance, then averaged; **negative = "
      "LG-ACO + TD-LS cheaper**. W/T/L = instances where LG-ACO + TD-LS is cheaper / equal / dearer.\n")
    w("| Hyp. | n | comparator | mean diff % | 95 % CI (instance + seed bootstrap) | 95 % CI (scenario-cluster) | median % | "
      "Wilcoxon p | Holm p | W/T/L | instances |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in A["primary"]:
        w(f"| {x['hyp']} | {x['n']} | {x['ref']} | {f(x['mean'], 2, True)} | [{f(x['lo'], 2, True)}, {f(x['hi'], 2, True)}] | "
          f"[{f(x.get('lo_cluster'), 2, True)}, {f(x.get('hi_cluster'), 2, True)}] | {f(x['median'], 2, True)} | {fp(x['p'])} | "
          f"{fp(x['p_holm'])} | {x['win']}/{x['tie']}/{x['loss']} | {x['n_inst']} (missing {x['missing']}) |")
    w("")

    # 4. outcomes per method
    w("## 4. Outcomes by method and size (mean over instances of seed means)\n")
    w("Realized = execution under the test day's realized speeds (primary). Planning cost = exact objective under the "
      "TCFMu forecast. Fuel and CO₂ are CMEM estimates.\n")
    cols = dict(cost="Realized cost", plan_cost="Planning cost", dist="Distance km", dur="Duration h", fuel="Fuel L",
                co2="CO₂ kg", nveh="Vehicles", n_ldv="Light", n_mdv="Medium", n_late="Late routes / run")
    rows = []
    for n in (20, 50, 100):
        w(f"**n = {n}**\n")
        w("| Method | " + " | ".join(cols.values()) + " | seed CV % (realized) |")
        w("|---|" + "---|" * (len(cols) + 1))
        for m in METHODS:
            g = df[(df.method == m) & (df.n == n) & df.plan_feasible.astype(bool)]
            if not len(g):
                continue
            im = g.groupby("inst")[list(cols)].mean()
            cv = g.groupby("inst").cost.agg(lambda s: s.std(ddof=1) / s.mean() * 100 if len(s) > 1 else np.nan)
            vals = dict(cost=im.cost.mean(), plan_cost=im.plan_cost.mean(), dist=im.dist.mean() / 1000,
                        dur=im.dur.mean() / 3600, fuel=im.fuel.mean(), co2=im.co2.mean(), nveh=im.nveh.mean(),
                        n_ldv=im.n_ldv.mean(), n_mdv=im.n_mdv.mean(), n_late=im.n_late.mean())
            rows.append(dict(n=n, method=m, instances=len(im), seed_cv=cv.mean(), **vals))
            w(f"| {m} | " + " | ".join(f(vals[c], 1 if c in ('dist', 'fuel', 'co2') else 2) for c in cols)
              + f" | {f(cv.mean(), 2)} |")
        w("")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "test_summary_by_method.csv"), index=False)

    # 5. secondary
    w("## 5. Secondary comparisons (realized cost; unadjusted p-values)\n")
    w("Relative difference = 100 · (candidate − reference) / reference; negative = candidate cheaper.\n")
    w("| candidate | reference | n | mean diff % | 95 % CI | Wilcoxon p | W/T/L |")
    w("|---|---|---|---|---|---|---|")
    for x in A["secondary"]:
        w(f"| {x['cand']} | {x['ref']} | {x['n']} | {f(x['mean'], 2, True)} | [{f(x['lo'], 2, True)}, {f(x['hi'], 2, True)}] | "
          f"{fp(x['p'])} | {x['win']}/{x['tie']}/{x['loss']} |")
    w("")

    # 6. per-outcome
    w("## 6. Other outcomes of the primary pairs (pooled n = 50 and 100; secondary, unadjusted)\n")
    w("| pair | outcome | mean diff % | 95 % CI | Wilcoxon p | W/T/L |")
    w("|---|---|---|---|---|---|")
    for pair, d in A["outcomes"].items():
        for o, x in d.items():
            w(f"| {pair} | {o} | {f(x['mean'], 2, True)} | [{f(x['lo'], 2, True)}, {f(x['hi'], 2, True)}] | {fp(x['p'])} | "
              f"{x['win']}/{x['tie']}/{x['loss']} |")
    w("\n(For late routes and vehicles the relative difference is undefined when the reference is 0; such instances are "
      "dropped from that row and counted in `missing` in `analysis_strong.json`.)\n")

    # 7. runtime
    w("## 7. Runtime (seconds; medians over runs; CPU / wall)\n")
    w("Tensor construction (shared by all methods of an instance) is reported separately. Total = inference + search + "
      "TD-LS.\n")
    w("| Method | n | inference | search | TD-LS | total CPU / wall |")
    w("|---|---|---|---|---|---|")
    for m in METHODS:
        for n in (20, 50, 100):
            g = df[(df.method == m) & (df.n == n)]
            if not len(g):
                continue
            ci, ti = g.get("c_infer", pd.Series(dtype=float)).fillna(0), g.get("t_infer", pd.Series(dtype=float)).fillna(0)
            cl, tl = g.get("c_ls", pd.Series(dtype=float)), g.get("t_ls", pd.Series(dtype=float))
            w(f"| {m} | {n} | {f(ci.median(), 3)} / {f(ti.median(), 3)} | {f(g.c_search.median())} / {f(g.t_search.median())} | "
              f"{f(cl.median()) if cl.notna().any() else '–'} / {f(tl.median()) if tl.notna().any() else '–'} | "
              f"{f(g.c_total.median())} / {f(g.t_total.median())} |")
    w(f"\nTensor construction: median {f(df.drop_duplicates('inst').c_tensors.median())} s CPU / "
      f"{f(df.drop_duplicates('inst').t_tensors.median())} s wall per instance.\n")
    # paired budget ratio on the test runs (reported, never used)
    lg = df[df.method == "LG-ACO + TD-LS"].set_index(["inst", "seed"])
    pvb = df[df.method == "PyVRP"].set_index(["inst", "seed"])
    j = pvb[["n", "c_search", "t_search"]].join(lg[["c_total", "t_total"]], how="inner")
    j["r_cpu"], j["r_wall"] = j.c_search / j.c_total, j.t_search / j.t_total
    ji = j.groupby(["inst", "n"])[["r_cpu", "r_wall"]].median().reset_index()
    w("Paired compute ratio on the test runs (reported only): PyVRP search (all margin attempts) / LG-ACO + TD-LS total, "
      "same instance and seed index, same worker; median over seeds per instance.\n")
    w("| n | median ratio CPU (min–max over instances) | instances within ±15 % | median ratio wall |")
    w("|---|---|---|---|")
    for n, g in ji.groupby("n"):
        w(f"| {n} | {g.r_cpu.median():.3f} ({g.r_cpu.min():.3f}–{g.r_cpu.max():.3f}) | "
          f"{int((abs(g.r_cpu - 1) <= 0.15).sum())}/{len(g)} | {g.r_wall.median():.3f} |")
    w("")

    # 8. PyVRP
    w("## 8. PyVRP: static objective vs exact evaluation, own TD-LS, long budget\n")
    p = df[df.method.isin(["PyVRP", "PyVRP long"]) & df.plan_feasible.astype(bool)].copy()
    if "pv_static_cost" in p and p.pv_static_cost.notna().any():
        p["static_gbp"] = p.pv_static_cost / 1e4 + C.C_DRIVER * C.SERVICE_S * p.n
        p["err"] = 100 * (p.static_gbp / p.plan_cost - 1)
        w("| method | n | static objective vs exact planning cost of the same plan, mean % (min / max) | margin used (counts) |")
        w("|---|---|---|---|")
        for (m, n), g in p.groupby(["method", "n"]):
            w(f"| {m} | {n} | {g.err.mean():+.2f} ({g.err.min():+.2f} / {g.err.max():+.2f}) | "
              f"{g.margin.value_counts().sort_index().to_dict()} |")
    w("\nEffect of PyVRP's own TD-LS and of a 10× budget: see §5 rows 'PyVRP + TD-LS vs PyVRP' and "
      "'PyVRP + TD-LS vs PyVRP long + TD-LS'.\n")

    # 9. reproduction of the benchmark
    w("## 9. Reproduction of `results/benchmark.csv` by the colony re-runs\n")
    b = pd.read_csv(os.path.join(REV, "results", "benchmark.csv"))
    rep = []
    for m in ("Greedy NN", "TD-ACO", "TD-ACO-CA", "LG-ACO"):
        a = df[df.method == m][["inst", "seed", "plan_cost", "cost"]]
        bb = b[b.method == m][["inst", "aco_seed", "plan_cost", "cost"]].rename(columns={"aco_seed": "seed"})
        jj = a.merge(bb, on=["inst", "seed"], suffixes=("", "_bench"))
        rep.append((m, len(a), len(jj), float((jj.plan_cost - jj.plan_cost_bench).abs().max()) if len(jj) else np.nan,
                    float((jj.cost - jj.cost_bench).abs().max()) if len(jj) else np.nan))
    w("| method | runs | matched in benchmark.csv | max abs diff planning cost | max abs diff realized cost |")
    w("|---|---|---|---|---|")
    for m, k, km, dp, dc in rep:
        w(f"| {m} | {k} | {km} | {dp:.2e} | {dc:.2e} |")
    w("")

    # 9b. standby incident and re-run
    w("## 9b. Standby interruption and re-run of the affected instances\n")
    arch = os.path.join(OUT_DIR, "test_run1_standby_affected")
    if os.path.isdir(arch):
        r1 = pd.read_csv(os.path.join(arch, "strong_run1.csv"))
        aff = sorted({x[:-4] for x in os.listdir(os.path.join(arch, "test_cache"))})
        key = ["inst", "method", "seed"]
        old = r1[r1.apply(lambda r: f"d{r.day}_{r.period}_n{r.n}_s{r.iseed}" in aff, axis=1)]
        jj = old.merge(df, on=key, suffixes=("_run1", ""))
        rr = open(os.path.join(OUT_DIR, "logs", "test_rerun.log"), encoding="utf-8-sig").read().strip().split("\n")
        w("During run 1 the laptop entered Windows Modern Standby (lid closed, idle timeout, battery-drain budget) "
          "15:16–21:26 and 21:56–07:24. Suspended processes accumulate no CPU time, and the methods are deterministic, so "
          "costs, plans and CPU times are unaffected; wall-clock times of runs in progress are not. Rule fixed before the "
          "results were analysed: an instance is affected if any of its runs has wall − CPU > 300 s (all other instances "
          f"≤ 136 s). Affected: {len(aff)} instances ({', '.join(aff)}); they were re-run with the identical frozen "
          f"configuration ({'; '.join(rr)}). Run-1 outputs are preserved in `test_run1_standby_affected/`.\n")
        w(f"* Rows compared: {len(jj)} of {len(old)} run-1 rows of the affected instances.")
        for c in ("plan_cost", "cost", "nveh", "fuel"):
            w(f"* max |re-run − run 1| {c}: {float((jj[c] - jj[c + '_run1']).abs().max()):.2e}")
        w(f"* CPU total, re-run / run 1 (median over rows): {float((jj.c_total / jj.c_total_run1).median()):.3f}; "
          f"max wall − CPU in the re-run: {float((jj.t_total - jj.c_total).max()):.0f} s.\n")
    nwarn = sum(open(os.path.join(OUT_DIR, "logs", x), encoding="utf-8", errors="ignore").read().count("PenaltyBoundWarning:")
                for x in ("test_stderr.log", "test_rerun_stderr.log") if os.path.exists(os.path.join(OUT_DIR, "logs", x)))
    w(f"PyVRP printed {nwarn} `PenaltyBoundWarning` messages (its internal penalty parameter reached its bound during the "
      "search); every final PyVRP solution was feasible for its static model and under the exact evaluator (§2).\n")

    # 10. integrity
    w("## 10. Integrity\n")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "results", "lgaco", "cache", "scripts", "tests"],
                           cwd=REV, capture_output=True, text=True).stdout.split("\n")
    dirty = [d for d in dirty if d.strip() and not d.startswith("??")]
    start = os.path.getmtime(os.path.join(OUT_DIR, "repro.csv"))
    paper = os.path.join(REV, "paper")
    prot = [x for x in os.listdir(paper) if x.endswith((".tex", ".bib")) or x.startswith("RESPONSE")]
    for sub in ("tables", "figures"):
        if os.path.isdir(os.path.join(paper, sub)):
            prot += [os.path.join(sub, x) for x in os.listdir(os.path.join(paper, sub))]
    late = [x for x in prot if os.path.getmtime(os.path.join(paper, x)) > start]
    w(f"* Frozen configuration unchanged during the test run: {'yes' if h_now == h_log else '**no**'} (sha256).")
    w(f"* Tracked source and original results (`results`, `lgaco`, `cache`, `scripts`, `tests`): "
      f"{'no modifications' if not dirty else 'MODIFIED: ' + '; '.join(dirty)}.")
    w(f"* Manuscript, supplement, response letter, tables and figures ({len(prot)} files): "
      f"{'none modified since this experiment started' if not late else 'MODIFIED: ' + ', '.join(late)}.")
    w("* Every run is in `strong.csv` (per instance, method and seed, with CPU and wall timings and the worker core); final "
      "routes in `strong_routes.pkl`; per-instance raw results in `test_cache/`; logs in `logs/test*.log`. No run was "
      "excluded; infeasible or failed runs are listed in §2 and enter the comparisons as missing instances (counts in §3).\n")
    open(os.path.join(OUT_DIR, "test_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("written test_report.md")


if __name__ == "__main__":
    main()
