"""Fleet-level problem instances and terminal-to-terminal time-dependent tensors.

An instance consists of D depots, n customers (each in a distinct network node)
with demands, and a heterogeneous fleet: for every (depot, vehicle class) pair -
a *vehicle group* - a limited number of identical vehicles.  All vehicles are
dispatched at the same time (the end of the issue hour).

The terminals are indexed 0..D-1 (depots) and D..D+n-1 (customers).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .emissions import CAP
from .network import td_dijkstra


@dataclass
class Instance:
    day: int
    period: str
    n: int
    D: int
    seed: int
    depots: np.ndarray        # (D,) node ids
    cust: np.ndarray          # (n,) node ids
    demand: np.ndarray        # (n,) kg
    g_dep: np.ndarray         # (G,) depot index of every vehicle group
    g_cls: np.ndarray         # (G,) vehicle class index of every vehicle group
    g_cnt: np.ndarray         # (G,) vehicles available in every group
    meta: dict = field(default_factory=dict)

    @property
    def issue_hour(self):
        """Absolute hour that has just been completed when the plan is made."""
        return self.day * 24 + C.DISPATCH_ISSUE_HOURS[self.period]

    @property
    def terminals(self):
        return np.concatenate([self.depots, self.cust])

    @property
    def G(self):
        return len(self.g_dep)

    @property
    def name(self):
        return f"d{self.day}_{self.period}_n{self.n}_D{self.D}_s{self.seed}"


DEPOT_COUNTS = (1, 2, 4, 6)


def depot_nodes(net, D):
    """Deterministic depot sites: D points spread on a ring around the
    activity-weighted centre of the network, snapped to the nearest node
    (a single depot is placed at the centre)."""
    w = np.sqrt(net.weight.astype(float))
    lat0 = float(np.sum(w * net.lat) / w.sum())
    lon0 = float(np.sum(w * net.lon) / w.sum())
    if D == 1:
        pts = [(lat0, lon0)]
    else:
        rad_lat = 0.45 * (net.lat.max() - net.lat.min()) / 2.0
        rad_lon = 0.45 * (net.lon.max() - net.lon.min()) / 2.0
        pts = [(lat0 + rad_lat * math.sin(2 * math.pi * k / D + math.pi / 4),
                lon0 + rad_lon * math.cos(2 * math.pi * k / D + math.pi / 4)) for k in range(D)]
    out = []
    for la, lo in pts:
        d2 = ((net.lat - la) * 111.0) ** 2 + ((net.lon - lo) * 85.0) ** 2
        for cand in np.argsort(d2):
            if int(cand) not in out:
                out.append(int(cand))
                break
    return np.array(out)


def make_instance(net, day, period, n, D=4, seed=0, slack=C.FLEET_SLACK):
    rng = np.random.default_rng([C.SEED, day, C.DISPATCH_ISSUE_HOURS[period], n, D, seed])
    depots = depot_nodes(net, D)
    p = np.sqrt(net.weight.astype(float))
    for d_alt in DEPOT_COUNTS:                       # no customer on any candidate depot site
        p[depot_nodes(net, d_alt)] = 0.0
    p = p / p.sum()
    cust = rng.choice(net.N, size=n, replace=False, p=p)
    demand = np.round(rng.uniform(*C.DEMAND_RANGE, size=n))
    per_group = max(1, math.ceil(slack * demand.sum() / (D * CAP.sum())))
    g_dep = np.repeat(np.arange(D), len(CAP))
    g_cls = np.tile(np.arange(len(CAP)), D)
    g_cnt = np.full(D * len(CAP), per_group)
    return Instance(day, period, n, D, seed, depots, cust, demand, g_dep, g_cls, g_cnt)


@dataclass
class Tensors:
    TT: np.ndarray      # (B, S, S) travel time (s) when leaving at slot b
    DI: np.ndarray      # (B, S, S) path length (m)
    DR: np.ndarray      # (B, S, S) sum of d * v^2 along the path
    PRED: np.ndarray    # (B, S, N) predecessor trees of the fastest paths


def build_tensors(net, inst, window, time_dependent=True):
    """Fastest-path profiles between all terminals for departures at
    0, SLOT_S, 2 SLOT_S, ... seconds after dispatch.

    window : (N, H) node speeds in m/s for the H hours after dispatch (the
             planner's traffic information, or the realised speeds)."""
    ve = net.edge_speed(window).tolist()
    term = inst.terminals
    S, B = len(term), C.N_SLOTS
    TT = np.zeros((B, S, S))
    DI = np.zeros((B, S, S))
    DR = np.zeros((B, S, S))
    PRED = np.zeros((B, S, net.N), dtype=np.int16)
    for b in range(B if time_dependent else 1):
        t0 = b * C.SLOT_S
        for s in range(S):
            tt, di, dr, pred = td_dijkstra(net, int(term[s]), t0, ve)
            TT[b, s], DI[b, s], DR[b, s], PRED[b, s] = tt[term], di[term], dr[term], pred
    if not time_dependent:
        TT[1:], DI[1:], DR[1:], PRED[1:] = TT[0], DI[0], DR[0], PRED[0]
    return Tensors(TT, DI, DR, PRED)


def fleet_groups(D, demand, slack=C.FLEET_SLACK):
    per_group = max(1, math.ceil(slack * demand.sum() / (D * CAP.sum())))
    return (np.repeat(np.arange(D), len(CAP)), np.tile(np.arange(len(CAP)), D), np.full(D * len(CAP), per_group))


def with_depots(net, inst, D):
    """Same customers and demands served from D depots (fleet re-split over the depots)."""
    g_dep, g_cls, g_cnt = fleet_groups(D, inst.demand)
    return Instance(inst.day, inst.period, inst.n, D, inst.seed, depot_nodes(net, D), inst.cust.copy(),
                    inst.demand.copy(), g_dep, g_cls, g_cnt)


def sub_problem(inst, ten, depot, cust_idx, unlimited=True):
    """Single-depot sub-problem (depot index `depot`, customers `cust_idx`) with
    tensors sliced from the parent instance."""
    cust_idx = np.asarray(cust_idx)
    idx = np.concatenate([[depot], inst.D + cust_idx])
    g = np.nonzero(inst.g_dep == depot)[0]
    cnt = np.full(len(g), len(cust_idx)) if unlimited else inst.g_cnt[g].copy()
    sub = Instance(inst.day, inst.period, len(cust_idx), 1, inst.seed, inst.depots[[depot]], inst.cust[cust_idx],
                   inst.demand[cust_idx], np.zeros(len(g), dtype=np.int64), inst.g_cls[g].copy(), cnt)
    st = Tensors(ten.TT[:, idx][:, :, idx], ten.DI[:, idx][:, :, idx], ten.DR[:, idx][:, :, idx], ten.PRED[:, idx])
    return sub, st
