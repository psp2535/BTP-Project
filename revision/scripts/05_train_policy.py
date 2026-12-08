"""Train the learned visibility (REINFORCE) on development-day instances.

usage: python 05_train_policy.py <variant> <seed> [steps]
  variant: gnn     node inputs = road-network GNN embedding (LG-ACO)
           coord   node inputs = normalised coordinates
           nofeat  no node-identity inputs
           gnnph   as gnn, but half of the updates sample with warmed-up trails
Planner inputs are the cross-fitted TCFMu forecasts of the development days.
Outputs: cache/policy_<variant>_s<seed>.pt, results/train_<variant>_s<seed>.csv
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.aco import Planner  # noqa: E402
from lgaco.instance import build_tensors, make_instance  # noqa: E402
from lgaco.network import load_network  # noqa: E402
from lgaco.policy import VisibilityNet, instance_features, reinforce_loss, to_numpy  # noqa: E402

SIZES = (20, 50, 100)
TRAIN_SEEDS, VAL_SEEDS = (100, 101, 102, 103), (200,)


def build_pool(net):
    path = os.path.join(C.CACHE_DIR, "dev_pool.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    pool = {"train": [], "val": []}
    for kind, seeds in (("train", TRAIN_SEEDS), ("val", VAL_SEEDS)):
        for day, period in C.DEV_SCENARIOS:
            for n in SIZES:
                for s in seeds:
                    inst = make_instance(net, day, period, n, D=4, seed=s)
                    ten = build_tensors(net, inst, W[f"tcfmu_{day}_{period}"])
                    ten.PRED = None
                    pool[kind].append((inst, ten))
        print("pool", kind, len(pool[kind]), flush=True)
    pickle.dump(pool, open(path, "wb"))
    return pool


def main():
    variant, seed = sys.argv[1], int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng([C.SEED, seed, 7])
    net = load_network()
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
    node_feats = {"gnn": emb["z"], "gnnph": emb["z"], "coord": emb["coords"], "nofeat": None}[variant]
    pool = build_pool(net)
    # two training seeds per (scenario, size): 42 training and 21 validation instances.
    # Planners are rebuilt on demand to keep the memory footprint small.
    train = [(i, t, instance_features(Planner(i, t), node_feats)) for i, t in pool["train"] if i.seed in TRAIN_SEEDS[:2]]
    val = [(i, t, instance_features(Planner(i, t), node_feats)) for i, t in pool["val"]]
    val_ref = [Planner(i, t).reference_cost() for i, t, _ in val]   # greedy with the hand-crafted visibility
    del pool
    d_node = train[0][2]["node"].shape[1]
    model = VisibilityNet(d_node)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)

    def validate():
        model.eval()
        r_s, r_a = [], []
        for (i_, t_, f), g in zip(val, val_ref):
            pl = Planner(i_, t_)
            with torch.no_grad():
                pl.set_residual(to_numpy(model(f)))
            res = pl.construct(pl.new_trails(), np.random.default_rng(1), 20, q0=0.0)
            r_s.append(res["cost"].mean() / g)
            r_a.append(pl.run(n_iters=10, n_ants=20, seed=1)["cost"] / g)
        model.train()
        return float(np.mean(r_s)), float(np.mean(r_a))

    log, best, t0 = [], np.inf, time.time()
    vs, va = validate()
    log.append(dict(step=0, loss=np.nan, train_ratio=np.nan, val_sample=vs, val_aco10=va, seconds=0.0))
    print(log[-1], flush=True)
    run_loss, run_ratio = [], []
    for step in range(1, steps + 1):
        opt.zero_grad()
        total = 0.0
        for k in rng.choice(len(train), size=4, replace=False):
            i_, t_, f = train[k]
            pl = Planner(i_, t_)
            resid = model(f)
            PH = None
            if variant == "gnnph" and rng.random() < 0.5:
                pl.set_residual(to_numpy(resid))
                PH = pl.run(n_iters=int(rng.integers(1, 11)), n_ants=20, seed=int(rng.integers(1 << 30)))["trails"]
            loss, cost = reinforce_loss(pl, resid, rng, n_ants=20, PH=PH)
            total = total + loss / 4.0
            run_ratio.append(cost.mean() / pl.scale / pl.n)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss.append(float(total))
        if step % 100 == 0:
            vs, va = validate()
            log.append(dict(step=step, loss=float(np.mean(run_loss)), train_ratio=float(np.mean(run_ratio)),
                            val_sample=vs, val_aco10=va, seconds=time.time() - t0))
            print(log[-1], flush=True)
            run_loss, run_ratio = [], []
            if va < best:
                best = va
                torch.save(dict(state=model.state_dict(), d_node=d_node, variant=variant, seed=seed, step=step,
                                val_aco10=va, val_sample=vs, beta=C.ACO["beta"]),
                           os.path.join(C.CACHE_DIR, f"policy_{variant}_s{seed}.pt"))
    pd.DataFrame(log).to_csv(os.path.join(C.RESULTS_DIR, f"train_{variant}_s{seed}.csv"), index=False)


if __name__ == "__main__":
    main()
