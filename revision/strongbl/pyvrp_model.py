"""Static approximation of an instance for PyVRP 0.14.1, and back-conversion.

IMPORTANT - what PyVRP solves here is NOT our problem:

* PyVRP has static (time-independent) integer travel times and arc costs.  We
  aggregate the forecast time-dependent tensors over departure slots
  (``AGGREGATIONS``); the time dependence of travel times and fuel is lost.
* PyVRP arc costs cannot depend on the payload.  The fuel of a leg is priced at
  half of the vehicle's capacity (the same proxy as the colony's visibility);
  the load-dependent CMEM weight term is therefore approximated.
* Everything else is represented exactly: four depots, two vehicle classes per
  depot with a limited number of vehicles (one PyVRP vehicle type per
  (depot, class) group), capacities, fixed vehicle costs, the 300 s service time
  and a route-duration limit (with an optional safety margin, see the
  experiment protocol).

The static objective is  sum_routes f_h + sum_arcs c_h(i, j), with
    c_h(i, j) = c_d * TT_ij + c_f * (e_time_h TT_ij + e_mass_h (curb_h + Q_h / 2) DI_ij + e_drag_h DR_ij)
on aggregated tensors, in units of 1e-4 GBP.  It omits the driver wage for the
service time, which is the same constant for every plan.

Every PyVRP plan is converted back to (group, [customers]) and evaluated with
the exact planning evaluator (``strongbl.tdeval``) and the common executor
(``lgaco.aco.evaluate``); PyVRP's own objective value is never reported as a cost.
"""
from __future__ import annotations

import time

import numpy as np

from lgaco import config as C
from lgaco.emissions import CAP, CURB, E_DRAG, E_MASS, E_TIME, FIXED

SCALE = 1.0e4   # integer cost units per GBP

# slot sets over which the forecast tensors are averaged (slots are 30 min apart, 0..16 = 0..8 h)
AGGREGATIONS = {
    "slot0": [0],                       # conditions at dispatch
    "mean17": list(range(C.N_SLOTS)),   # whole 8 h horizon
    "mean8": list(range(8)),            # first 3.5 h
}


def static_matrices(inst, ten, aggregation):
    """Aggregated travel-time matrix (s) and class-specific arc-cost matrices (GBP)."""
    slots = AGGREGATIONS[aggregation]
    TT = ten.TT[slots].mean(0)
    DI = ten.DI[slots].mean(0)
    DR = ten.DR[slots].mean(0)
    cost = []
    for u in range(len(CAP)):
        fuel = E_TIME[u] * TT + E_MASS[u] * (CURB[u] + 0.5 * CAP[u]) * DI + E_DRAG[u] * DR
        cost.append(C.C_DRIVER * TT + C.C_FUEL * fuel)
    return TT, cost


def build_data(inst, ten, aggregation, margin):
    """pyvrp.ProblemData of the static approximation.  Vehicle type index == vehicle group index."""
    import pyvrp
    TT, cost = static_matrices(inst, ten, aggregation)
    D, n = inst.D, inst.n
    m = pyvrp.Model()
    locs = [m.add_location(x=float(i), y=0.0) for i in range(D + n)]   # coordinates are not used
    depots = [m.add_depot(locs[d], name=f"depot{d}") for d in range(D)]
    for j in range(n):
        m.add_client(locs[D + j], delivery=int(round(inst.demand[j])), service_duration=int(C.SERVICE_S),
                     name=f"c{j}")
    profiles = [m.add_profile(name=f"class{u}") for u in range(len(CAP))]
    dur = np.rint(TT).astype(np.int64)
    for u, p in enumerate(profiles):
        cu = np.rint(cost[u] * SCALE).astype(np.int64)
        for a in range(D + n):
            for b in range(D + n):
                if a != b:
                    m.add_edge(locs[a], locs[b], distance=int(cu[a, b]), duration=int(dur[a, b]), profile=p)
    shift = int(np.floor(C.T_MAX_S * (1.0 - margin)))
    for g in range(inst.G):
        u, d = int(inst.g_cls[g]), int(inst.g_dep[g])
        m.add_vehicle_type(num_available=int(inst.g_cnt[g]), capacity=int(CAP[u]), start_depot=depots[d],
                           end_depot=depots[d], fixed_cost=int(round(FIXED[u] * SCALE)), shift_duration=shift,
                           unit_distance_cost=1, unit_duration_cost=0, profile=profiles[u], name=f"g{g}")
    return m.data()


def to_routes(solution):
    """PyVRP solution -> [(group, [customer indices])]; client k of the model is customer k."""
    out = []
    for r in solution.routes():
        seq = [int(a.idx) for a in r.schedule() if a.is_client()]
        if seq:
            out.append((int(r.vehicle_type()), seq))
    return out


def static_cost(inst, ten, aggregation, routes):
    """Static objective (GBP, without the constant service-time wage) of a plan under the
    same rounded matrices as the PyVRP model - used to test the model mapping."""
    TT, cost = static_matrices(inst, ten, aggregation)
    D = inst.D
    tot = 0
    for g, seq in routes:
        u, d = int(inst.g_cls[g]), int(inst.g_dep[g])
        cu = np.rint(cost[u] * SCALE).astype(np.int64)
        stops = [d] + [D + j for j in seq] + [d]
        tot += int(round(FIXED[u] * SCALE)) + int(sum(cu[a, b] for a, b in zip(stops[:-1], stops[1:])))
    return tot


def solve(inst, ten, aggregation, margin, iterations, seed):
    """Solve the static approximation.  Returns (routes, info)."""
    import pyvrp
    from pyvrp.stop import MaxIterations
    t0, c0 = time.perf_counter(), time.process_time()
    data = build_data(inst, ten, aggregation, margin)
    t_build = time.perf_counter() - t0
    t1, c1 = time.perf_counter(), time.process_time()
    res = pyvrp.solve(data, stop=MaxIterations(int(iterations)), seed=int(seed), collect_stats=False, display=False)
    t_solve, c_solve = time.perf_counter() - t1, time.process_time() - c1
    best = res.best
    routes = to_routes(best)
    info = dict(pv_feasible=bool(best.is_feasible()), pv_complete=bool(best.is_complete()),
                pv_cost=int(res.cost()) if best.is_feasible() else None, pv_iters=int(res.num_iterations),
                pv_build_s=t_build, pv_solve_s=t_solve, pv_solve_cpu=c_solve,
                pv_total_cpu=time.process_time() - c0)
    return routes, info
