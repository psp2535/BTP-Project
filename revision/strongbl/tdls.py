"""Fleet-level, time-dependent local search (variable neighbourhood descent).

The search improves a feasible fleet plan under the *exact* planning objective
of the colony (``strongbl.tdeval``): time-dependent interpolated travel times,
load-dependent CMEM fuel, fixed vehicle cost and driver wage.  Every candidate
route is re-evaluated completely (no approximate deltas: under time dependence
the cost of a route changes downstream of every modification).  Routes are
independent in the objective, so the change of a move is
    sum(cost of new routes) - sum(cost of the routes they replace).

Neighbourhoods (applied in this fixed order; after an improving move the descent
restarts with the first one):

  intra-route   two_opt        reverse a segment of one route
                or_opt         move a segment of 1-3 customers to another position of its route
  inter-route   relocate       customer reassignment: move one customer next to one of its K
                               nearest neighbours in another route, or into a new route of any
                               vehicle group with a free vehicle (route opening)
                swap           exchange a customer with one of its K nearest neighbours in another route
                two_opt_star   exchange route tails between two routes at a customer and one of its
                               K nearest neighbours (both routes keep their depot and class)
  fleet-level   reassign       give a whole route to another vehicle group: depot reassignment,
                               vehicle-class reassignment, or both (both orientations of the route)
                merge          concatenate two routes into one vehicle of any admissible group
                split          split a route into two; one part keeps the vehicle, the other is
                               given a free vehicle of any group
                eliminate      remove a route and re-insert its customers one by one at their
                               cheapest feasible positions in the other routes

Only feasible moves are considered (capacity, route duration <= T_max under the
planner's tensors, number of vehicles per group).  Within a neighbourhood the
best improving move is applied (best improvement); ties are broken by the
generation order, so the search is deterministic.
"""
from __future__ import annotations

import time

import numpy as np

from lgaco import config as C
from lgaco.emissions import CAP, CURB, E_DRAG, E_MASS, E_TIME

from .tdeval import Evaluator

EPS = 1e-6           # minimum improvement (GBP) for a move to be accepted
OPERATORS = ("two_opt", "or_opt", "relocate", "swap", "two_opt_star", "reassign", "merge", "split", "eliminate")


def neighbour_lists(inst, ten, K):
    """K nearest customers of every customer by the symmetric half-load leg cost of
    the light class at dispatch (the hand-crafted visibility's cost measure)."""
    D, n = inst.D, inst.n
    TT, DI, DR = ten.TT[0, D:, D:], ten.DI[0, D:, D:], ten.DR[0, D:, D:]
    u = 0
    c = C.C_DRIVER * TT + C.C_FUEL * (E_TIME[u] * TT + E_MASS[u] * (CURB[u] + 0.5 * CAP[u]) * DI + E_DRAG[u] * DR)
    c = np.minimum(c, c.T)
    np.fill_diagonal(c, np.inf)
    K = min(K, n - 1)
    return np.argsort(c, axis=1, kind="stable")[:, :K]


class LocalSearch:
    def __init__(self, inst, ten, K=10, operators=OPERATORS, max_moves=100000):
        self.ev = Evaluator(inst, ten)
        self.inst = inst
        self.n, self.G = inst.n, inst.G
        self.g_cnt = np.asarray(inst.g_cnt, dtype=np.int64)
        self.nb = neighbour_lists(inst, ten, K)
        self.operators = tuple(operators)
        self.max_moves = max_moves

    # ------------------------------------------------------------------ state
    def _index(self):
        self.route_of = np.full(self.n, -1, dtype=np.int64)
        self.pos_of = np.full(self.n, -1, dtype=np.int64)
        for r, (_, s) in enumerate(self.R):
            for p, j in enumerate(s):
                self.route_of[j] = r
                self.pos_of[j] = p
        self.used = np.bincount([g for g, _ in self.R], minlength=self.G)

    def _free(self, extra_free=()):
        """Groups with a free vehicle, counting the vehicles of `extra_free` routes as released."""
        used = self.used.copy()
        for r in extra_free:
            used[self.R[r][0]] -= 1
        return used

    # ------------------------------------------------------------------ evaluation of candidate moves
    def _best(self, moves):
        """moves: list of (old route ids, [(group, seq), ...]).  Returns (delta, move) of the best
        feasible move, or (inf, None)."""
        if not moves:
            return np.inf, None
        flat_s, flat_g, owner = [], [], []
        for m, (_, new) in enumerate(moves):
            for g, s in new:
                flat_s.append(s)
                flat_g.append(g)
                owner.append(m)
        res = self.ev.routes_batch(flat_s, flat_g)
        owner = np.asarray(owner)
        M = len(moves)
        new_cost = np.bincount(owner, weights=res["cost"], minlength=M)
        bad = np.bincount(owner, weights=(~res["feas"]).astype(float), minlength=M) > 0
        old_cost = np.array([sum(self.cost[r] for r in old) for old, _ in moves])
        delta = new_cost - old_cost
        # vehicle-group availability
        for m, (old, new) in enumerate(moves):
            if bad[m] or delta[m] >= -EPS:
                continue
            used = self.used.copy()
            for r in old:
                used[self.R[r][0]] -= 1
            for g, s in new:
                if len(s):
                    used[g] += 1
            if np.any(used > self.g_cnt):
                bad[m] = True
        delta = np.where(bad, np.inf, delta)
        k = int(np.argmin(delta))
        return float(delta[k]), moves[k]

    def _apply(self, move):
        old, new = move
        keep = [rt for r, rt in enumerate(self.R) if r not in set(old)]
        keep_cost = [c for r, c in enumerate(self.cost) if r not in set(old)]
        new_ne = [(g, list(s)) for g, s in new if len(s)]
        if new_ne:
            res = self.ev.routes_batch([s for _, s in new_ne], [g for g, _ in new_ne])
            keep += new_ne
            keep_cost += list(res["cost"])
        self.R, self.cost = keep, keep_cost
        self._index()

    # ------------------------------------------------------------------ neighbourhoods
    def _two_opt(self):
        moves = []
        for r, (g, s) in enumerate(self.R):
            if (g, tuple(s)) in self.intra_done or len(s) < 2:
                continue
            L = len(s)
            for i in range(L - 1):
                for j in range(i + 1, L):
                    moves.append(((r,), [(g, s[:i] + s[i:j + 1][::-1] + s[j + 1:])]))
        return moves

    def _or_opt(self):
        moves = []
        for r, (g, s) in enumerate(self.R):
            if (g, tuple(s)) in self.intra_done or len(s) < 2:
                continue
            L = len(s)
            for k in (1, 2, 3):
                for i in range(L - k + 1):
                    seg, rest = s[i:i + k], s[:i] + s[i + k:]
                    for p in range(len(rest) + 1):
                        if p == i:
                            continue
                        moves.append(((r,), [(g, rest[:p] + seg + rest[p:])]))
        return moves

    def _relocate(self):
        moves = []
        free = self.g_cnt - self.used
        for c in range(self.n):
            a, i = self.route_of[c], self.pos_of[c]
            ga, sa = self.R[a]
            sa2 = sa[:i] + sa[i + 1:]
            for v in self.nb[c]:
                b = self.route_of[v]
                if b == a:
                    continue
                gb, sb = self.R[b]
                j = self.pos_of[v]
                moves.append(((a, b), [(ga, sa2), (gb, sb[:j] + [c] + sb[j:])]))
                moves.append(((a, b), [(ga, sa2), (gb, sb[:j + 1] + [c] + sb[j + 1:])]))
            # route opening: c alone in a free vehicle of any group
            if len(sa) > 1:
                for g in range(self.G):
                    if free[g] > 0:
                        moves.append(((a,), [(ga, sa2), (g, [c])]))
        return moves

    def _swap(self):
        moves = []
        for c in range(self.n):
            a, i = self.route_of[c], self.pos_of[c]
            for v in self.nb[c]:
                b = self.route_of[v]
                if b == a or v < c and c in self.nb[v]:
                    continue                      # each unordered pair once
                ga, sa = self.R[a]
                gb, sb = self.R[b]
                j = self.pos_of[v]
                sa2, sb2 = list(sa), list(sb)
                sa2[i], sb2[j] = v, c
                moves.append(((a, b), [(ga, sa2), (gb, sb2)]))
        return moves

    def _two_opt_star(self):
        moves = []
        for c in range(self.n):
            a, i = self.route_of[c], self.pos_of[c]
            for v in self.nb[c]:
                b = self.route_of[v]
                if b == a:
                    continue
                ga, sa = self.R[a]
                gb, sb = self.R[b]
                j = self.pos_of[v]
                # new arc c -> v
                moves.append(((a, b), [(ga, sa[:i + 1] + sb[j:]), (gb, sb[:j] + sa[i + 1:])]))
                # new arc v -> c
                moves.append(((a, b), [(ga, sa[:i] + sb[j + 1:]), (gb, sb[:j + 1] + sa[i:])]))
        return moves

    def _reassign(self):
        moves = []
        free = self.g_cnt - self.used
        for r, (g, s) in enumerate(self.R):
            for g2 in range(self.G):
                if g2 == g or free[g2] <= 0:
                    continue
                moves.append(((r,), [(g2, list(s))]))
                if len(s) > 1:
                    moves.append(((r,), [(g2, s[::-1])]))
        return moves

    def _merge(self):
        moves = []
        R = len(self.R)
        for a in range(R):
            for b in range(a + 1, R):
                ga, sa = self.R[a]
                gb, sb = self.R[b]
                used = self._free((a, b))
                for g in range(self.G):
                    if used[g] >= self.g_cnt[g]:
                        continue
                    moves.append(((a, b), [(g, sa + sb)]))
                    moves.append(((a, b), [(g, sb + sa)]))
        return moves

    def _split(self):
        moves = []
        free = self.g_cnt - self.used
        for r, (g, s) in enumerate(self.R):
            for p in range(1, len(s)):
                for g2 in range(self.G):
                    if free[g2] <= 0:
                        continue
                    moves.append(((r,), [(g, s[:p]), (g2, s[p:])]))
                    moves.append(((r,), [(g2, s[:p]), (g, s[p:])]))
        return moves

    def _eliminate(self):
        """Best route elimination by sequential cheapest feasible re-insertion (exact evaluation).
        Returns a list with at most one (already evaluated) move per route."""
        moves = []
        for r, (g, s) in enumerate(self.R):
            others = [(rr, list(self.R[rr][1])) for rr in range(len(self.R)) if rr != r]
            if not others:
                continue
            cur = {rr: seq for rr, seq in others}
            cur_cost = {rr: self.cost[rr] for rr, _ in others}
            ok = True
            for c in s:
                cand_s, cand_g, cand_k = [], [], []
                for rr, seq in cur.items():
                    gg = self.R[rr][0]
                    for p in range(len(seq) + 1):
                        cand_s.append(seq[:p] + [c] + seq[p:])
                        cand_g.append(gg)
                        cand_k.append(rr)
                res = self.ev.routes_batch(cand_s, cand_g)
                inc = res["cost"] - np.array([cur_cost[k] for k in cand_k])
                inc = np.where(res["feas"], inc, np.inf)
                k = int(np.argmin(inc))
                if not np.isfinite(inc[k]):
                    ok = False
                    break
                cur[cand_k[k]] = cand_s[k]
                cur_cost[cand_k[k]] = float(res["cost"][k])
            if ok:
                touched = tuple([r] + [rr for rr, _ in others if cur[rr] != self.R[rr][1]])
                moves.append((touched, [(self.R[rr][0], cur[rr]) for rr in touched[1:]]))
        return moves

    # ------------------------------------------------------------------ driver
    def run(self, routes):
        """Improve a feasible plan.  Returns (routes, stats)."""
        t0, c0 = time.perf_counter(), time.process_time()
        self.R = [(int(g), [int(j) for j in s]) for g, s in routes if len(s)]
        start = self.ev.plan(self.R)
        if not start["feasible"]:
            raise ValueError(f"local search needs a feasible start plan: {start}")
        self.cost = list(self.ev.routes_batch([s for _, s in self.R], [g for g, _ in self.R])["cost"])
        self._index()
        self.intra_done = set()
        gen = {op: getattr(self, "_" + op) for op in self.operators}
        n_moves = {op: 0 for op in self.operators}
        gain = {op: 0.0 for op in self.operators}
        total = 0
        k = 0
        while k < len(self.operators) and total < self.max_moves:
            op = self.operators[k]
            d, mv = self._best(gen[op]())
            if mv is not None and d < -EPS:
                self._apply(mv)
                n_moves[op] += 1
                gain[op] += -d
                total += 1
                k = 0
            else:
                if op == "or_opt" and self.operators[:2] == ("two_opt", "or_opt"):
                    # both intra-route neighbourhoods found nothing on the current plan:
                    # its routes are intra-optimal and need not be searched again
                    self.intra_done |= {(g, tuple(s)) for g, s in self.R}
                k += 1
        end = self.ev.plan(self.R)
        stats = dict(ls_seconds=time.perf_counter() - t0, ls_cpu=time.process_time() - c0, ls_moves=total,
                     ls_evals=self.ev.n_evals, plan_before=start["cost"], plan_after=end["cost"],
                     hit_move_cap=total >= self.max_moves,
                     **{f"mv_{op}": n_moves[op] for op in self.operators},
                     **{f"gain_{op}": gain[op] for op in self.operators})
        assert end["feasible"], end
        assert end["cost"] <= start["cost"] + 1e-6, (start["cost"], end["cost"])
        return [(g, list(s)) for g, s in self.R], stats
