"""Tests of the PyVRP static approximation (strongbl.pyvrp_model).

The model mapping (PyVRP's objective = our static cost of the converted plan),
route assignment, vehicle-group limits, duration limit of the static model and
determinism.  Uses only validation instances.
Run:  python -m pytest tests/test_strongbl_pyvrp.py -q
"""
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pyvrp = pytest.importorskip("pyvrp")

from lgaco import config as C  # noqa: E402
from strongbl.pyvrp_model import AGGREGATIONS, build_data, solve, static_cost, static_matrices  # noqa: E402
from strongbl.tdeval import Evaluator  # noqa: E402

POOL = pickle.load(open(os.path.join(C.CACHE_DIR, "val_pool.pkl"), "rb"))


@pytest.mark.parametrize("k,agg", [(0, "slot0"), (1, "mean17"), (2, "mean8")])
def test_mapping_and_assignment(k, agg):
    inst, ten = POOL[k]
    routes, info = solve(inst, ten, agg, 0.0, 300, 0)
    assert info["pv_feasible"] and info["pv_complete"]
    # PyVRP's objective of its solution equals our static cost of the converted plan
    assert info["pv_cost"] == static_cost(inst, ten, agg, routes)
    p = Evaluator(inst, ten).plan(routes)
    assert p["served_once"] and p["groups_ok"]
    # capacity holds exactly (PyVRP integer demands are the rounded demands, which are integers)
    assert np.allclose(inst.demand, np.round(inst.demand))


def test_static_duration_limit_respected():
    inst, ten = POOL[2]
    margin = 0.05
    data = build_data(inst, ten, "mean17", margin)
    res = pyvrp.solve(data, stop=pyvrp.stop.MaxIterations(300), seed=0, collect_stats=False, display=False)
    shift = int(np.floor(C.T_MAX_S * (1 - margin)))
    for r in res.best.routes():
        assert r.duration() <= shift
        assert r.start_depot() == r.end_depot() == int(inst.g_dep[r.vehicle_type()])


def test_static_matrices_are_aggregates():
    inst, ten = POOL[1]
    TT, cost = static_matrices(inst, ten, "slot0")
    assert np.allclose(TT, ten.TT[0])
    TT, _ = static_matrices(inst, ten, "mean17")
    assert np.allclose(TT, ten.TT.mean(0))
    assert set(AGGREGATIONS) == {"slot0", "mean17", "mean8"}
    assert cost[1].mean() > cost[0].mean()           # medium-duty legs cost more than light-duty legs


def test_deterministic_given_seed_and_iterations():
    inst, ten = POOL[1]
    a, ia = solve(inst, ten, "mean17", 0.0, 400, 3)
    b, ib = solve(inst, ten, "mean17", 0.0, 400, 3)
    assert a == b and ia["pv_cost"] == ib["pv_cost"]
