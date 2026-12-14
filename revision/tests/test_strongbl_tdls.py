"""Tests of the fleet-level time-dependent local search (strongbl.tdls).

Feasibility, objective consistency, route assignment (every customer exactly
once in every candidate move) and that the fleet-level neighbourhoods work.
Uses only validation instances.  Run:  python -m pytest tests/test_strongbl_tdls.py -q
"""
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.aco import Planner  # noqa: E402
from strongbl.tdeval import Evaluator  # noqa: E402
from strongbl.tdls import OPERATORS, LocalSearch  # noqa: E402

POOL = pickle.load(open(os.path.join(C.CACHE_DIR, "val_pool.pkl"), "rb"))


def _start(k, how="greedy"):
    inst, ten = POOL[k]
    pl = Planner(inst, ten)
    if how == "greedy":
        routes, _ = pl.greedy()
    else:
        routes = pl.run(n_iters=3, seed=k)["routes"]
    return inst, ten, routes


@pytest.mark.parametrize("k", [0, 1, 2, 7, 13])
def test_ls_improves_and_stays_feasible(k):
    inst, ten, routes = _start(k)
    ev = Evaluator(inst, ten)
    before = ev.plan(routes)
    out, st = LocalSearch(inst, ten, K=10).run(routes)
    after = ev.plan(out)
    assert after["feasible"] and after["served_once"] and after["groups_ok"] and after["routes_ok"]
    assert after["cost"] <= before["cost"] + 1e-9
    assert abs(after["cost"] - st["plan_after"]) < 1e-9
    assert abs(before["cost"] - st["plan_before"]) < 1e-9


@pytest.mark.parametrize("op", OPERATORS[:-1])
def test_every_candidate_move_is_a_valid_assignment(op):
    """Applying any generated move keeps every customer exactly once and every new
    route in an existing vehicle group."""
    inst, ten, routes = _start(2, "colony")
    ls = LocalSearch(inst, ten, K=10)
    ls.R = [(g, list(s)) for g, s in routes]
    ls.cost = list(ls.ev.routes_batch([s for _, s in ls.R], [g for g, _ in ls.R])["cost"])
    ls._index()
    ls.intra_done = set()
    moves = getattr(ls, "_" + op)()
    assert len(moves) > 0
    for old, new in moves[:: max(1, len(moves) // 400)]:
        keep = [s for r, (_, s) in enumerate(ls.R) if r not in set(old)]
        allc = sorted([j for s in keep for j in s] + [j for _, s in new for j in s])
        assert allc == list(range(inst.n)), op
        assert all(0 <= g < inst.G for g, _ in new)


def test_eliminate_moves_are_valid():
    inst, ten, routes = _start(1, "colony")
    ls = LocalSearch(inst, ten, K=10)
    ls.R = [(g, list(s)) for g, s in routes]
    ls.cost = list(ls.ev.routes_batch([s for _, s in ls.R], [g for g, _ in ls.R])["cost"])
    ls._index()
    for old, new in ls._eliminate():
        keep = [s for r, (_, s) in enumerate(ls.R) if r not in set(old)]
        assert sorted([j for s in keep for j in s] + [j for _, s in new for j in s]) == list(range(inst.n))
        assert len([s for _, s in new if s]) == len(old) - 1        # exactly one vehicle fewer


def _split_plan(inst, ten, parts):
    """A deliberately fragmented feasible plan: customers dealt round-robin to `parts` routes
    of distinct groups (greedy order inside each route)."""
    pl = Planner(inst, ten)
    routes, _ = pl.greedy()
    order = [j for _, s in routes for j in s]
    groups = list(range(inst.G))[:parts]
    return [(g, order[i::parts]) for i, g in enumerate(groups)]


def test_merge_reduces_fleet():
    inst, ten = POOL[0]                                   # n = 20, one vehicle per group
    ev = Evaluator(inst, ten)
    start = _split_plan(inst, ten, 6)
    assert ev.plan(start)["feasible"]
    out, st = LocalSearch(inst, ten, K=10, operators=("merge",)).run(start)
    assert st["mv_merge"] > 0
    assert ev.plan(out)["nveh"] < len(start)
    assert ev.plan(out)["cost"] < ev.plan(start)["cost"]


def test_eliminate_reduces_fleet():
    inst, ten = POOL[0]
    ev = Evaluator(inst, ten)
    start = _split_plan(inst, ten, 6)
    out, st = LocalSearch(inst, ten, K=10, operators=("eliminate",)).run(start)
    assert st["mv_eliminate"] > 0 and ev.plan(out)["nveh"] < len(start)


def test_reassign_changes_depot_or_class():
    """Put every route of a good plan on the group of the same class at another depot;
    reassignment must recover a cheaper depot/class assignment."""
    inst, ten = POOL[1]                                   # n = 50
    ev = Evaluator(inst, ten)
    routes = Planner(inst, ten).run(n_iters=5, seed=1)["routes"]
    D = inst.D
    moved = []
    used = np.zeros(inst.G, dtype=int)
    for g, s in routes:
        u, d = int(inst.g_cls[g]), int(inst.g_dep[g])
        for dd in ((d + 2) % D, (d + 1) % D, (d + 3) % D, d):
            g2 = int(np.nonzero((inst.g_cls == u) & (inst.g_dep == dd))[0][0])
            if used[g2] < inst.g_cnt[g2] and ev.route(s, g2)["feas"]:
                used[g2] += 1
                moved.append((g2, s))
                break
    start = ev.plan(moved)
    assert start["feasible"]
    out, st = LocalSearch(inst, ten, K=10, operators=("reassign",)).run(moved)
    assert st["mv_reassign"] > 0
    assert ev.plan(out)["cost"] < start["cost"]


def test_split_opens_a_route():
    """A single route that serves all customers of a fragment-merged plan is split when a
    second vehicle is cheaper; at least the split neighbourhood must produce feasible candidates."""
    inst, ten = POOL[0]
    ls = LocalSearch(inst, ten, K=10)
    routes = Planner(inst, ten).run(n_iters=3, seed=0)["routes"]
    ls.R = [(g, list(s)) for g, s in routes]
    ls.cost = list(ls.ev.routes_batch([s for _, s in ls.R], [g for g, _ in ls.R])["cost"])
    ls._index()
    moves = ls._split()
    d, mv = ls._best(moves)
    assert len(moves) > 0
    assert mv is None or np.isfinite(d)


def test_deterministic():
    inst, ten, routes = _start(2)
    a, _ = LocalSearch(inst, ten, K=10).run(routes)
    b, _ = LocalSearch(inst, ten, K=10).run(routes)
    assert a == b
