"""Tests of the exact planning evaluator (strongbl.tdeval).

Objective consistency, load-dependent fuel, feasibility checks and route
assignment.  Uses only development-day validation instances (cache/val_pool.pkl).
Run:  python -m pytest tests/test_strongbl_tdeval.py -q
"""
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.aco import Planner  # noqa: E402
from lgaco.emissions import CAP, CURB, E_DRAG, E_MASS, E_TIME, FIXED  # noqa: E402
from strongbl.tdeval import Evaluator  # noqa: E402

POOL = pickle.load(open(os.path.join(C.CACHE_DIR, "val_pool.pkl"), "rb"))
CASES = [0, 1, 2, 4]          # n = 20, 50, 100 (evening Feb 2) and n = 50 (morning Feb 3)


def _plans(k, n_iters=5):
    inst, ten = POOL[k]
    out = []
    for ca in (False, True):
        pl = Planner(inst, ten, class_aware=ca)
        r = pl.run(n_iters=n_iters, seed=k)
        out.append((r["routes"], r["cost"]))
    pl = Planner(inst, ten)
    routes, c = pl.greedy()
    out.append((routes, c))
    return inst, ten, out


@pytest.mark.parametrize("k", CASES)
def test_objective_matches_colony(k):
    """The evaluator reproduces the colony's planning cost of its own plans."""
    inst, ten, plans = _plans(k)
    ev = Evaluator(inst, ten)
    for routes, cost in plans:
        p = ev.plan(routes)
        assert p["served_once"] and p["groups_ok"]
        assert abs(p["cost"] - cost) < 1e-8 * max(1.0, cost), (p["cost"], cost)


def _reference_route(inst, ten, g, seq, empty=False):
    """Brute-force route evaluation: explicit payload on every leg (no Proposition 2).
    empty=True drives the same route without load."""
    ev = Evaluator(inst, ten)
    D = inst.D
    u, dep = int(inst.g_cls[g]), int(inst.g_dep[g])
    dem = np.zeros(inst.n) if empty else inst.demand.astype(float)
    payload = float(dem[seq].sum())
    stops = [dep] + [D + j for j in seq] + [dep]
    t, fuel = 0.0, 0.0
    for k, (p, q) in enumerate(zip(stops[:-1], stops[1:])):
        b, fr = ev._slot(np.array([t]))
        tt = ev._lerp(ten.TT, b, fr, p, q)[0]
        di = ev._lerp(ten.DI, b, fr, p, q)[0]
        dr = ev._lerp(ten.DR, b, fr, p, q)[0]
        fuel += E_TIME[u] * tt + E_MASS[u] * (CURB[u] + payload) * di + E_DRAG[u] * dr
        t += tt
        if k < len(seq):
            t += C.SERVICE_S
            payload -= float(dem[seq[k]])
    assert abs(payload) < 1e-9
    return fuel, t, FIXED[u] + C.C_DRIVER * t + C.C_FUEL * fuel


@pytest.mark.parametrize("k", CASES)
def test_load_dependent_fuel(k):
    """Fuel with the true payload on each leg equals the one-pass evaluation (Prop. 2),
    and the payload matters (an empty-vehicle evaluation is cheaper)."""
    inst, ten, plans = _plans(k)
    ev = Evaluator(inst, ten)
    for routes, _ in plans:
        for g, seq in routes:
            fuel_ref, dur_ref, cost_ref = _reference_route(inst, ten, g, seq)
            r = ev.route(seq, g)
            assert abs(r["fuel"] - fuel_ref) < 1e-10 * max(1.0, fuel_ref)
            assert abs(r["dur"] - dur_ref) < 1e-6
            assert abs(r["cost"] - cost_ref) < 1e-9 * max(1.0, cost_ref)
            # the payload matters: the same route driven empty burns strictly less fuel
            fuel_empty, _, _ = _reference_route(inst, ten, g, seq, empty=True)
            assert fuel_empty < r["fuel"]
            # and the weight term equals e_mass * sum_l (curb + payload_l) d_l, i.e. the difference
            # to the empty route is e_mass * sum_l payload_l d_l > 0
            assert abs((r["fuel"] - fuel_empty) - (fuel_ref - fuel_empty)) < 1e-10


def test_feasibility_checks():
    inst, ten = POOL[2]                      # n = 100
    ev = Evaluator(inst, ten)
    n = inst.n
    g_light = int(np.nonzero(inst.g_cls == 0)[0][0])
    # capacity: all customers on one light vehicle
    r = ev.route(list(range(n)), g_light)
    assert not r["cap_ok"]
    # duration: 100 customers with 300 s service each exceed 8 h
    assert r["dur"] > C.T_MAX_S and not r["dur_ok"]
    # a single customer is feasible
    assert ev.route([0], g_light)["feas"]
    # plan-level checks: duplicates, unserved customers, vehicle-group limits
    pl = Planner(inst, ten)
    routes, _ = pl.greedy()
    p = ev.plan(routes)
    assert p["feasible"]
    dup = routes + [(routes[0][0], [routes[0][1][0]])]
    assert ev.plan(dup)["duplicates"] == 1 and not ev.plan(dup)["feasible"]
    miss = [(g, s[1:]) if i == 0 else (g, s) for i, (g, s) in enumerate(routes)]
    assert ev.plan(miss)["unserved"] == 1 and not ev.plan(miss)["feasible"]
    over = [(routes[0][0], s) for _, s in routes]          # every route in the same group
    if len(routes) > inst.g_cnt[routes[0][0]]:
        assert not ev.plan(over)["groups_ok"]


def test_empty_route_costs_nothing():
    inst, ten = POOL[0]
    r = Evaluator(inst, ten).routes_batch([[], [0]], [0, 0])
    assert r["cost"][0] == 0.0 and r["feas"][0]
    assert r["cost"][1] > FIXED[int(inst.g_cls[0])]


def test_batch_equals_single():
    inst, ten = POOL[1]
    ev = Evaluator(inst, ten)
    rng = np.random.default_rng(0)
    seqs = [list(rng.permutation(inst.n)[: rng.integers(1, 12)]) for _ in range(50)]
    groups = list(rng.integers(0, inst.G, size=50))
    b = ev.routes_batch(seqs, groups)
    for i, (s, g) in enumerate(zip(seqs, groups)):
        r = ev.route(s, g)
        assert abs(r["cost"] - b["cost"][i]) < 1e-9
        assert abs(r["dur"] - b["dur"][i]) < 1e-9


def test_capacity_classes():
    assert CAP[0] < CAP[1] and FIXED[0] < FIXED[1]
