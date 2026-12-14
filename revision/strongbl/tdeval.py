"""Exact planning-cost evaluator of fleet plans (the colony's own accounting).

A plan is a list of routes ``(group, [customer indices])``.  Every route starts
at its depot at t = 0 (dispatch).  The cost of a route of class h is

    f_h + c_d * duration + c_f * fuel,

computed exactly as in ``lgaco.aco.Planner.construct``:

* travel time, distance and drag sum of a leg are read from the planner's
  tensors by linear interpolation between departure slots (``Planner._lerp``,
  departure time clipped to [0, T_max]);
* engine and drag fuel are accumulated per leg; the weight term uses the true
  payload on every leg through Proposition 2 of the paper,
      sum_l e_mass (curb + payload_l) d_l = e_mass [(curb + Q) Lambda - W],
  where Q is the delivered load, Lambda the route length and W = sum_l Phi_l d_l;
* duration = time of return to the depot, including 300 s service per customer.

A route is feasible if its delivered load does not exceed the capacity of its
class and its duration does not exceed T_max (constraint (14) of the paper).
A plan is feasible if, in addition, every customer is served exactly once and
no vehicle group is used more often than it has vehicles.

The evaluator is vectorised over a batch of routes, so that local search can
score thousands of candidate routes per call.
"""
from __future__ import annotations

import numpy as np

from lgaco import config as C
from lgaco.emissions import CAP, CURB, E_DRAG, E_MASS, E_TIME, FIXED

DUR_TOL = 1e-6   # seconds; tolerance of the duration check


class Evaluator:
    def __init__(self, inst, ten, c_fuel=C.C_FUEL, c_driver=C.C_DRIVER):
        self.inst, self.ten = inst, ten
        self.n, self.D, self.G = inst.n, inst.D, inst.G
        self.B = C.N_SLOTS
        self.TT, self.DI, self.DR = ten.TT, ten.DI, ten.DR
        self.demand = inst.demand.astype(float)
        self.g_dep = np.asarray(inst.g_dep, dtype=np.int64)
        self.g_cls = np.asarray(inst.g_cls, dtype=np.int64)
        self.g_cnt = np.asarray(inst.g_cnt, dtype=np.int64)
        self.c_fuel, self.c_driver = c_fuel, c_driver
        self.n_evals = 0                    # number of single-route evaluations (for reporting)

    # ------------------------------------------------------------------ helpers (as Planner)
    def _slot(self, t):
        x = np.clip(t, 0.0, C.T_MAX_S) / C.SLOT_S
        b = np.minimum(x.astype(int), self.B - 2)
        return b, x - b

    @staticmethod
    def _lerp(T, b, fr, p, q):
        return T[b, p, q] * (1.0 - fr) + T[b + 1, p, q] * fr

    # ------------------------------------------------------------------ batch evaluation
    def routes_batch(self, seqs, groups):
        """Evaluate routes.  seqs: list of customer lists; groups: sequence of group ids.

        Returns a dict of arrays (one entry per route): cost, fuel, dur, dist, load, fixed,
        feas (capacity and duration), cap_ok, dur_ok.  Empty routes cost 0 and are feasible."""
        M = len(seqs)
        groups = np.asarray(groups, dtype=np.int64).reshape(M)
        lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=M)
        L = int(lens.max()) if M else 0
        S = np.full((M, max(L, 1)), -1, dtype=np.int64)
        for r, s in enumerate(seqs):
            if len(s):
                S[r, :len(s)] = s
        self.n_evals += M
        u = self.g_cls[groups]
        dep = self.g_dep[groups]
        D = self.D
        t = np.zeros(M)
        fuel = np.zeros(M)
        r_dist = np.zeros(M)
        r_w = np.zeros(M)
        r_q = np.zeros(M)
        prev = dep.copy()
        TT, DI, DR = self.TT, self.DI, self.DR
        for k in range(L):
            act = lens > k
            node = np.where(act, D + S[:, k], prev)
            b, fr = self._slot(t)
            tt = self._lerp(TT, b, fr, prev, node)
            di = self._lerp(DI, b, fr, prev, node)
            dr = self._lerp(DR, b, fr, prev, node)
            fuel = np.where(act, fuel + (E_TIME[u] * tt + E_DRAG[u] * dr), fuel)
            r_w = np.where(act, r_w + r_q * di, r_w)
            r_dist = np.where(act, r_dist + di, r_dist)
            t = np.where(act, t + tt + C.SERVICE_S, t)
            q = np.where(act, self.demand[np.maximum(S[:, k], 0)], 0.0)
            r_q = r_q + q
            prev = node
        # close the routes (return to the depot), as Planner.construct.close
        b, fr = self._slot(t)
        ttr = self._lerp(TT, b, fr, prev, dep)
        dir_ = self._lerp(DI, b, fr, prev, dep)
        drr = self._lerp(DR, b, fr, prev, dep)
        rd = r_dist + dir_
        rw = r_w + r_q * dir_
        fuel = fuel + (E_TIME[u] * ttr + E_DRAG[u] * drr + E_MASS[u] * ((CURB[u] + r_q) * rd - rw))
        dur = t + ttr
        nonempty = lens > 0
        fixed = np.where(nonempty, FIXED[u], 0.0)
        fuel = np.where(nonempty, fuel, 0.0)
        dur = np.where(nonempty, dur, 0.0)
        dist = np.where(nonempty, rd, 0.0)
        cost = fixed + self.c_driver * dur + self.c_fuel * fuel
        cap_ok = r_q <= CAP[u] + 1e-9
        dur_ok = dur <= C.T_MAX_S + DUR_TOL
        return dict(cost=cost, fuel=fuel, dur=dur, dist=dist, load=r_q, fixed=fixed,
                    cap_ok=cap_ok, dur_ok=dur_ok, feas=cap_ok & dur_ok, nonempty=nonempty)

    def route(self, seq, group):
        """Single route; returns a dict of floats/bools."""
        r = self.routes_batch([list(seq)], [group])
        return {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in r.items()}

    # ------------------------------------------------------------------ plans
    def plan(self, routes):
        """Exact planning cost and feasibility of a fleet plan.

        Returns dict(cost, fuel, dur, dist, fixed, nveh, n_ldv, n_mdv, maxdur,
        feasible, served_once, groups_ok, routes_ok, unserved, duplicates)."""
        routes = [(int(g), [int(j) for j in s]) for g, s in routes if len(s)]
        if routes:
            r = self.routes_batch([s for _, s in routes], [g for g, _ in routes])
        else:
            r = dict(cost=np.zeros(0), fuel=np.zeros(0), dur=np.zeros(0), dist=np.zeros(0),
                     fixed=np.zeros(0), feas=np.zeros(0, dtype=bool))
        seen = np.zeros(self.n, dtype=np.int64)
        for _, s in routes:
            for j in s:
                seen[j] += 1
        used = np.bincount([g for g, _ in routes], minlength=self.G) if routes else np.zeros(self.G, dtype=np.int64)
        served_once = bool(np.all(seen == 1))
        groups_ok = bool(np.all(used <= self.g_cnt))
        routes_ok = bool(np.all(r["feas"]))
        cls = [int(self.g_cls[g]) for g, _ in routes]
        return dict(cost=float(r["cost"].sum()), fuel=float(r["fuel"].sum()), dur=float(r["dur"].sum()),
                    dist=float(r["dist"].sum()), fixed=float(r["fixed"].sum()), nveh=len(routes),
                    n_ldv=cls.count(0), n_mdv=cls.count(1), maxdur=float(r["dur"].max()) if routes else 0.0,
                    feasible=served_once and groups_ok and routes_ok, served_once=served_once,
                    groups_ok=groups_ok, routes_ok=routes_ok, unserved=int((seen == 0).sum()),
                    duplicates=int((seen > 1).sum()))
