"""Smoke test of the instance generator, the ACO engine and the exact evaluator."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.aco import Planner, evaluate  # noqa: E402
from lgaco.forecast import TrafficStats, realized_window, static_window  # noqa: E402
from lgaco.instance import build_tensors, depot_nodes, make_instance  # noqa: E402
from lgaco.network import load_network  # noqa: E402

net = load_network()
for D in (1, 2, 4, 6):
    print("depots", D, [(int(net.rc[i, 0]), int(net.rc[i, 1])) for i in depot_nodes(net, D)])
stats = TrafficStats(net, [0, 1])
for n in (20, 50, 100):
    inst = make_instance(net, 2, "morning", n, D=4, seed=1)
    a = inst.issue_hour
    w_real = realized_window(net, a)
    t0 = time.time()
    ten = build_tensors(net, inst, w_real)
    t_ten = time.time() - t0
    ve_real = net.edge_speed(w_real).tolist()
    vff_e = net.edge_speed(stats.vff[:, None])[:, 0]
    pl = Planner(inst, ten)
    routes, cg = pl.greedy()
    ev = evaluate(net, inst, ten, routes, ve_real, vff_e)
    print(f"n={n} fleet per group {inst.g_cnt[0]} tensors {t_ten:.2f}s  greedy plan {cg:.2f} exact {ev['cost']:.2f} "
          f"veh {ev['nveh']} dist {ev['dist'] / 1000:.1f} km dur {ev['dur'] / 3600:.2f} h fuel {ev['fuel']:.1f} L maxdur {ev['maxdur'] / 3600:.2f} h")
    t0 = time.time()
    out = pl.run(n_iters=100, n_ants=20, seed=0)
    t_run = time.time() - t0
    ev = evaluate(net, inst, ten, out["routes"], ve_real, vff_e)
    served = sorted(j for _, s in out["routes"] for j in s)
    assert served == list(range(n)), "every customer exactly once"
    for g, s in out["routes"]:
        assert inst.demand[s].sum() <= [2585, 5080][inst.g_cls[g]] + 1e-6
    h = out["hist_best"]
    print(f"   ACS 100x20: plan {out['cost']:.2f} exact {ev['cost']:.2f} ({100 * (out['cost'] / cg - 1):+.1f}% vs greedy) "
          f"veh {ev['nveh']} classes {[int(inst.g_cls[g]) for g, _ in out['routes']]} late {ev['n_late']} time {t_run:.1f}s "
          f"it1 {h[0]:.1f} it10 {h[9]:.1f} it50 {h[49]:.1f} it100 {h[-1]:.1f}")
    out0 = pl.run(n_iters=100, n_ants=20, seed=0, alpha=0.0)
    print(f"   no pheromone: plan {out0['cost']:.2f}")
    # static planner evaluated under realised speeds
    ten_s = build_tensors(net, inst, static_window(stats), time_dependent=False)
    pls = Planner(inst, ten_s)
    outs = pls.run(n_iters=100, n_ants=20, seed=0)
    evs = evaluate(net, inst, ten_s, outs["routes"], ve_real, vff_e)
    print(f"   static-info ACS: plan {outs['cost']:.2f} realised {evs['cost']:.2f} late {evs['n_late']} maxdur {evs['maxdur'] / 3600:.2f}")
