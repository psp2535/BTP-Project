"""Main benchmark on the test days (Feb 5-8): every method plans on the same
instances with the same ant/iteration budget and is scored by executing its
plan under the realised speeds with the same objective.

usage: python 06_benchmark.py [n_jobs] [sizes, e.g. 20,50,100] [instance seeds] [aco seeds] [group] [tag]
  group core  baselines and the learned visibility at full strength (kappa = 1)
        lg    LG-ACO at the validation-selected strength (config.LG_STRENGTH) and its no-retraining ablations
        abl   retrained ablations (coordinates, no node input, trail-aware training)
Each (instance, group) is cached in results/bench<tag>/, so an interrupted run resumes.
Outputs (through 06b_merge.py): results/benchmark.csv (one row per instance x method x ACO seed),
         results/benchmark_curves.npz (best-so-far planning cost per iteration),
         results/benchmark_solutions.pkl (plans of selected instances for the figures)
"""
import os
import pickle
import subprocess
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CHECK = (1, 2, 5, 10, 25, 50, 100)
POLICY_SEED = 0
K = None   # filled from config.LG_STRENGTH

# name -> (traffic information, policy variant or None, alpha multiplier, heads, correction strength)
#   heads: "all", "ca" (class-aware hand-crafted rule), "cc" (arc corrections only), "se" (start/end corrections only)
#   strength None = config.LG_STRENGTH
METHODS = {
    "Classical ACO": ("static", None, 1.0, "all", 0.0),
    "TD-ACO (profile)": ("profile", None, 1.0, "all", 0.0),
    "TD-ACO": ("tcfmu", None, 1.0, "all", 0.0),
    "TD-ACO-CA": ("tcfmu", None, 1.0, "ca", 0.0),
    "TD-ACO (oracle)": ("oracle", None, 1.0, "all", 0.0),
    "TD-ACO no-pheromone": ("tcfmu", None, 0.0, "all", 0.0),
    # learned visibility exactly as trained (kappa = 1)
    "LG-ACO (k=1)": ("tcfmu", "gnn", 1.0, "all", 1.0),
    "LG-ACO no-pheromone (k=1)": ("tcfmu", "gnn", 0.0, "all", 1.0),
    "LG-ACO arcs-only (k=1)": ("tcfmu", "gnn", 1.0, "cc", 1.0),
    "LG-ACO start/end-only (k=1)": ("tcfmu", "gnn", 1.0, "se", 1.0),
    # learned visibility at the validation-selected strength: this is "LG-ACO" in the paper
    "LG-ACO": ("tcfmu", "gnn", 1.0, "all", None),
    "LG-ACO no-pheromone": ("tcfmu", "gnn", 0.0, "all", None),
    "LG-ACO arcs-only": ("tcfmu", "gnn", 1.0, "cc", None),
    "LG-ACO start/end-only": ("tcfmu", "gnn", 1.0, "se", None),
    # retrained ablations
    "LG-ACO coord": ("tcfmu", "coord", 1.0, "all", None),
    "LG-ACO nofeat": ("tcfmu", "nofeat", 1.0, "all", None),
    "LG-ACO ph-trained": ("tcfmu", "gnnph", 1.0, "all", None),
}
GROUPS = {
    "core": ["Classical ACO", "TD-ACO (profile)", "TD-ACO", "TD-ACO-CA", "LG-ACO (k=1)", "TD-ACO (oracle)",
             "TD-ACO no-pheromone", "LG-ACO no-pheromone (k=1)", "LG-ACO arcs-only (k=1)", "LG-ACO start/end-only (k=1)"],
    "lg": ["LG-ACO", "LG-ACO no-pheromone", "LG-ACO arcs-only", "LG-ACO start/end-only"],
    "abl": ["LG-ACO coord", "LG-ACO nofeat", "LG-ACO ph-trained"],
}
# these get every ACO seed; the other methods one
MAIN_METHODS = ("Classical ACO", "TD-ACO (profile)", "TD-ACO", "TD-ACO-CA", "LG-ACO", "LG-ACO (k=1)", "TD-ACO (oracle)")


def work(day, period, n, iseed, aco_seeds, keep_solution, tag="", group="core"):
    """One instance and one method group; the result is cached on disk so that an interrupted run can resume."""
    from lgaco import config as C0
    os.makedirs(os.path.join(C0.RESULTS_DIR, "bench" + tag), exist_ok=True)
    cache = os.path.join(C0.RESULTS_DIR, "bench" + tag, f"{group}_d{day}_{period}_n{n}_s{iseed}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import torch
    torch.set_num_threads(1)
    from lgaco import config as C
    from lgaco.aco import Planner, evaluate
    from lgaco.instance import build_tensors, make_instance
    from lgaco.network import load_network
    from lgaco.policy import load_policy, residual_for

    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
    feats = {"gnn": emb["z"], "gnnph": emb["z"], "coord": emb["coords"], "nofeat": None}
    inst = make_instance(net, day, period, n, D=4, seed=iseed)
    key = f"{day}_{period}"
    ve_real = net.edge_speed(W["oracle_" + key]).tolist()
    vff_e = net.edge_speed(W["vff_" + key][:, None])[:, 0]
    tens, t_ten = {}, {}
    for info in (("static", "profile", "tcfmu", "oracle") if group == "core" else ("tcfmu",)):
        t0 = time.perf_counter()
        tens[info] = build_tensors(net, inst, W[f"{info}_{key}"], time_dependent=info != "static")
        t_ten[info] = time.perf_counter() - t0
    rows, curves, sols = [], {}, {}
    keep = ("fuel", "dur", "dist", "fixed", "travel", "ff_time", "dist_cong", "dist_mod", "overtime", "n_late",
            "maxdur", "nveh", "served", "cost", "co2")

    def record(method, seed, routes, plan_cost, seconds, info="tcfmu", extra=None):
        ev = evaluate(net, inst, tens[info], routes, ve_real, vff_e)
        cls = [int(inst.g_cls[g]) for g, _ in routes]
        rows.append(dict(inst=inst.name, day=day, period=period, n=n, iseed=iseed, method=method, aco_seed=seed,
                         plan_cost=plan_cost, seconds=seconds, n_ldv=cls.count(0), n_mdv=cls.count(1),
                         **{k: ev[k] for k in keep}, **(extra or {})))
        return ev

    # greedy construction with the forecast information
    if group == "core":
        pl = Planner(inst, tens["tcfmu"])
        t0 = time.perf_counter()
        routes, c = pl.greedy()
        record("Greedy NN", 0, routes, c, time.perf_counter() - t0)
    for method in GROUPS[group]:
        info, variant, amul, heads, strength = METHODS[method]
        strength = C.LG_STRENGTH if strength is None else strength
        pl = Planner(inst, tens[info], class_aware=heads == "ca")
        t_inf = 0.0
        if variant is not None:
            path = os.path.join(C.CACHE_DIR, f"policy_{variant}_s{POLICY_SEED}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            net_pol, _ = load_policy(path)
            t0 = time.perf_counter()
            fcc, fst, fen = (strength * x for x in residual_for(net_pol, pl, feats[variant]))
            if heads == "cc":
                fst, fen = np.zeros_like(fst), np.zeros_like(fen)
            elif heads == "se":
                fcc = np.zeros_like(fcc)
            pl.set_residual((fcc, fst, fen))
            t_inf = time.perf_counter() - t0
        for s in (aco_seeds if method in MAIN_METHODS else aco_seeds[:1]):
            t0 = time.perf_counter()
            out = pl.run(seed=1000 * iseed + s, alpha=C.ACO["alpha"] * amul, checkpoints=CHECK)
            sec = time.perf_counter() - t0
            extra = dict(t_tensors=t_ten[info], t_infer=t_inf, t_iter=sec / len(out["hist_best"]))
            for k in CHECK:
                if k in out["snaps"]:
                    e = evaluate(net, inst, tens[info], out["snaps"][k], ve_real)
                    extra[f"real_{k}"] = e["cost"]
                    extra[f"plan_{k}"] = float(out["hist_best"][k - 1])
            record(method, s, out["routes"], out["cost"], sec + t_inf, info, extra)
            curves[f"{inst.name}|{method}|{s}"] = np.stack([out["hist_best"], out["hist_time"]])
            if keep_solution and s == aco_seeds[0]:
                sols[method] = out["routes"]
    if keep_solution and group == "core":
        sols["_inst"] = inst
        sols["_pred"] = {k: tens[k].PRED for k in ("tcfmu", "static")}
    result = (rows, curves, (inst.name, sols) if keep_solution and sols else None)
    pickle.dump(result, open(cache, "wb"))
    return result


if __name__ == "__main__":
    from lgaco import config as C
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    sizes = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [20, 50, 100]
    n_inst = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    n_aco = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    group = sys.argv[5] if len(sys.argv) > 5 else "core"
    tag = sys.argv[6] if len(sys.argv) > 6 else ""
    # instance seed is the outer loop: a complete (smaller) benchmark exists after every pass
    tasks = [(d, p, n, s, list(range(n_aco)), s == 0 and p == "morning", tag, group) for s in range(n_inst)
             for n in sorted(sizes) for (d, p) in C.TEST_SCENARIOS]
    t0 = time.time()
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(work)(*t) for t in tasks)
    print("done in", round(time.time() - t0), "s", flush=True)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "06b_merge.py"), tag])
