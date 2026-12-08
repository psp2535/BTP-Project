"""Development-set check of a trained visibility network: TD-ACO vs LG-ACO at the
full budget on the 21 validation instances (planning cost), by instance size.
usage: python 05b_validate_policy.py <policy file stem> [residual scale multiplier]"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def work(k, stem, mult):
    import torch
    torch.set_num_threads(1)
    from lgaco import config as C
    from lgaco.aco import Planner
    from lgaco.policy import load_policy, residual_for
    pool = pickle.load(open(os.path.join(C.CACHE_DIR, "val_pool.pkl"), "rb"))
    inst, ten = pool[k]
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
    net, ck = load_policy(os.path.join(C.CACHE_DIR, stem + ".pt"))
    feats = {"gnn": emb["z"], "gnnph": emb["z"], "coord": emb["coords"], "nofeat": None}[ck["variant"]]
    pl = Planner(inst, ten)
    g = pl.reference_cost()
    td = pl.run(seed=k)
    r = residual_for(net, pl, feats)
    pl.set_residual(tuple(mult * x for x in r))
    lg = pl.run(seed=k)
    cls = lambda o: sum(int(inst.g_cls[gg]) for gg, _ in o["routes"])  # noqa: E731
    return dict(inst=inst.name, n=inst.n, greedy=g, td10=td["hist_best"][9], td100=td["cost"], lg10=lg["hist_best"][9],
                lg100=lg["cost"], td_veh=len(td["routes"]), lg_veh=len(lg["routes"]), td_mdv=cls(td), lg_mdv=cls(lg), step=ck["step"])


if __name__ == "__main__":
    from lgaco import config as C
    stem = sys.argv[1]
    mult = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    vp = os.path.join(C.CACHE_DIR, "val_pool.pkl")
    if not os.path.exists(vp):
        pool = pickle.load(open(os.path.join(C.CACHE_DIR, "dev_pool.pkl"), "rb"))
        pickle.dump(pool["val"], open(vp, "wb"))
        del pool
    df = pd.DataFrame(Parallel(n_jobs=4)(delayed(work)(k, stem, mult) for k in range(21)))
    df["d10"] = 100 * (df.lg10 / df.td10 - 1)
    df["d100"] = 100 * (df.lg100 / df.td100 - 1)
    pd.set_option("display.width", 250)
    print(stem, "mult", mult, "checkpoint step", int(df.step.iloc[0]))
    print(df.groupby("n")[["d10", "d100", "td_veh", "lg_veh", "td_mdv", "lg_mdv"]].mean().round(2).to_string())
    print("all: d10 %.2f d100 %.2f  wins %d/%d" % (df.d10.mean(), df.d100.mean(), (df.d100 < 0).sum(), len(df)))
    df.to_csv(os.path.join(C.RESULTS_DIR, f"val_{stem}_m{mult}.csv"), index=False)
