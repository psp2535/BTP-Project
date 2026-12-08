"""Fleet-level ant colony system for the multi-depot, time-dependent,
heterogeneous-fleet green VRP.

Solution construction
---------------------
Every ant builds a complete fleet plan in exactly n steps (n = customers).  In
each step it serves one more customer, choosing between

* a *continue* move  (i -> j): the open vehicle drives from customer i to j;
* a *new-route* move (i -> depot, depot(g) -> j): the open vehicle returns to
  its depot and a vehicle of group g (depot, class) starts a new route at j.

A move is feasible when j is unserved, the remaining capacity covers its demand,
the vehicle can still return to its depot within the route-duration limit, and
(for new-route moves) a vehicle of group g is still available.

Trails
------
PHcc[i, j]   customer -> customer arcs
PHstart[g,j] first arc of a route of group g
PHend[i]     customer i is the last customer of its route
The trail of a new-route move is the geometric mean of PHend[i] and PHstart[g,j].

All ants are advanced in parallel with numpy.
"""
from __future__ import annotations

import time

import numpy as np

from . import config as C
from .emissions import CAP, CURB, E_DRAG, E_MASS, E_TIME, FIXED


class Planner:
    def __init__(self, inst, ten, beta=C.ACO["beta"], resid=None, c_fuel=C.C_FUEL, c_driver=C.C_DRIVER,
                 class_aware=False):
        """class_aware=True replaces the fixed cost f_h in the new-route visibility by
        f_h * Q_L / min(Q_h, unserved demand): the fixed cost per unit of capacity
        that the vehicle can still use (an expert rule for the fleet mix)."""
        self.inst, self.ten = inst, ten
        self.class_aware = class_aware
        self.c_fuel, self.c_driver = c_fuel, c_driver
        self.n, self.D, self.G = inst.n, inst.D, inst.G
        self.B = C.N_SLOTS
        self.beta = beta
        self.demand = inst.demand.astype(float)
        self.g_dep, self.g_cls, self.g_cnt = inst.g_dep, inst.g_cls, inst.g_cnt
        n, D, G = self.n, self.D, self.G
        TT, DI, DR = ten.TT, ten.DI, ten.DR
        U = len(CAP)
        # leg cost (GBP) of every vehicle class at a half-full load
        mass = (CURB + 0.5 * CAP)[:, None, None, None]
        self.leg = (c_driver * TT[None] + c_fuel * (
            E_TIME[:, None, None, None] * TT[None] + E_MASS[:, None, None, None] * mass * DI[None]
            + E_DRAG[:, None, None, None] * DR[None]))                      # (U, B, S, S)
        cc = self.leg[:, :, D:, D:]
        off = ~np.eye(n, dtype=bool)
        self.scale = float(np.median(cc[0, 0][off]))
        with np.errstate(divide="ignore"):
            hc = np.where(off[None, None], self.scale / np.maximum(cc, 1e-9), 0.0)
        self.Hc = hc                                                        # (U, B, n, n)
        self.cs = np.stack([FIXED[self.g_cls[g]] + self.leg[self.g_cls[g], 0, self.g_dep[g], D:]
                            for g in range(G)])                             # (G, n)
        self.cs_leg = self.cs - FIXED[self.g_cls][:, None]
        self.cr = np.stack([self.leg[self.g_cls[g], :, D:, self.g_dep[g]] for g in range(G)])  # (G, B, n)
        out = np.stack([TT[0, self.g_dep[g], D:] for g in range(G)])        # depot -> j at t = 0
        arr = out + C.SERVICE_S
        bb = np.minimum((arr // C.SLOT_S).astype(int), self.B - 1)
        back = np.stack([TT[bb[g], D + np.arange(n), self.g_dep[g]] for g in range(G)])
        self.start_ok = (arr + back <= C.T_MAX_S) & (self.demand[None, :] <= CAP[self.g_cls][:, None])
        self.Jc = D + np.arange(n)[None, :]
        self.set_residual(resid)
        self._ref = None

    # ------------------------------------------------------------------ learned residuals
    def set_residual(self, resid):
        """resid = (Fcc (n, n), Fstart (G, n), Fend (n,)) log-corrections of the
        visibility, or None for the hand-crafted visibility."""
        b = self.beta
        self.HcB = self.Hc ** b
        if resid is None:
            self.Mcc = None
            self.Mstart = np.ones((self.G, self.n))
            self.Mend = np.ones(self.n)
        else:
            fcc, fst, fen = resid
            self.Mcc = np.exp(b * fcc)
            self.Mstart = np.exp(b * fst)
            self.Mend = np.exp(b * fen)
        self.learned = resid is not None

    # ------------------------------------------------------------------ helpers
    def _slot(self, t):
        x = np.clip(t, 0.0, C.T_MAX_S) / C.SLOT_S
        b = np.minimum(x.astype(int), self.B - 2)
        return b, x - b

    @staticmethod
    def _lerp(T, b, fr, p, q):
        return T[b, p, q] * (1.0 - fr) + T[b + 1, p, q] * fr

    def new_trails(self, tau0=C.ACO["tau0"]):
        return [np.full((self.n, self.n), tau0), np.full((self.G, self.n), tau0), np.full(self.n, tau0)]

    # ------------------------------------------------------------------ construction
    def construct(self, PH, rng, n_ants, alpha=1.0, q0=0.5, xi=0.0, tau0=1.0, record=False):
        n, G, D = self.n, self.G, self.D
        A, O = n_ants, n + G * n
        TT, DI, DR = self.ten.TT, self.ten.DI, self.ten.DR
        PHcc, PHst, PHen = PH
        ar = np.arange(A)
        cur = np.zeros(A, dtype=np.int64)
        grp = np.zeros(A, dtype=np.int64)
        has = np.zeros(A, dtype=bool)
        stuck = np.zeros(A, dtype=bool)
        t = np.zeros(A)
        rem = np.zeros(A)
        unv = np.ones((A, n), dtype=bool)
        used = np.zeros((A, G), dtype=np.int64)
        fuel, dur, fixed, dist = np.zeros(A), np.zeros(A), np.zeros(A), np.zeros(A)
        nveh = np.zeros(A, dtype=np.int64)
        maxdur = np.zeros(A)
        r_dist, r_w, r_q = np.zeros(A), np.zeros(A), np.zeros(A)
        seq_j = np.full((A, n), -1, dtype=np.int64)
        seq_g = np.full((A, n), -1, dtype=np.int64)
        seq_new = np.zeros((A, n), dtype=bool)
        if record:
            rec_base = np.zeros((n, A, O), dtype=np.float32)
            rec_cur = np.zeros((n, A), dtype=np.int64)
            rec_has = np.zeros((n, A), dtype=bool)
            rec_ch = np.zeros((n, A), dtype=np.int64)
            rec_act = np.zeros((n, A), dtype=bool)

        def close(idx, b, fr):
            ci, gi = cur[idx], grp[idx]
            p, q, u = D + ci, self.g_dep[gi], self.g_cls[gi]
            ttr = self._lerp(TT, b, fr, p, q)
            dir_ = self._lerp(DI, b, fr, p, q)
            drr = self._lerp(DR, b, fr, p, q)
            rd = r_dist[idx] + dir_
            rw = r_w[idx] + r_q[idx] * dir_
            fuel[idx] += E_TIME[u] * ttr + E_DRAG[u] * drr + E_MASS[u] * ((CURB[u] + r_q[idx]) * rd - rw)
            d_route = t[idx] + ttr
            dur[idx] += d_route
            maxdur[idx] = np.maximum(maxdur[idx], d_route)
            dist[idx] += rd
            fixed[idx] += FIXED[u]
            nveh[idx] += 1

        for step in range(n):
            u = self.g_cls[grp]
            dep = self.g_dep[grp]
            b, fr = self._slot(t)
            p = D + cur
            # ---- continue moves
            tt_c = TT[b, p, D:] * (1.0 - fr)[:, None] + TT[b + 1, p, D:] * fr[:, None]
            arr = t[:, None] + tt_c + C.SERVICE_S
            b2, fr2 = self._slot(arr)
            ret = TT[b2, self.Jc, dep[:, None]] * (1.0 - fr2) + TT[b2 + 1, self.Jc, dep[:, None]] * fr2
            feas_c = unv & (self.demand[None, :] <= rem[:, None] + 1e-9) & (arr + ret <= C.T_MAX_S) & has[:, None]
            base_c = self.HcB[u, b, cur]
            if alpha > 0.0:
                base_c = base_c * (PHcc[cur] if alpha == 1.0 else PHcc[cur] ** alpha)
            base_c = np.where(feas_c, base_c, 0.0)
            # ---- new-route moves
            cr_a = np.where(has, self.cr[grp, b, cur] * (1.0 - fr) + self.cr[grp, b + 1, cur] * fr, 0.0)
            if self.class_aware:
                ru = np.maximum((unv * self.demand[None, :]).sum(1), 1.0)
                fx = FIXED[self.g_cls][None, :] * CAP[0] / np.minimum(CAP[self.g_cls][None, :], ru[:, None])
                hn = self.scale / (cr_a[:, None, None] + fx[:, :, None] + self.cs_leg[None])
            else:
                hn = self.scale / (cr_a[:, None, None] + self.cs[None])
            hn = hn * hn if self.beta == 2.0 else hn ** self.beta
            if alpha > 0.0:                              # geometric mean of the two trails
                pe = np.where(has, PHen[cur], 1.0) ** (0.5 * alpha)
                hn = hn * pe[:, None, None] * (PHst ** (0.5 * alpha))[None]
            feas_n = unv[:, None, :] & (used < self.g_cnt[None])[:, :, None] & self.start_ok[None]
            base_n = np.where(feas_n, hn, 0.0)
            if self.learned:
                sc_c = base_c * self.Mcc[cur]
                sc_n = base_n * (np.where(has, self.Mend[cur], 1.0)[:, None, None] * self.Mstart[None])
            else:
                sc_c, sc_n = base_c, base_n
            sc = np.concatenate([sc_c, sc_n.reshape(A, G * n)], axis=1)
            tot = sc.sum(1)
            stuck |= tot <= 0.0
            act = ~stuck
            # ---- pseudo-random proportional rule
            ch_g = sc.argmax(1)
            if q0 >= 1.0:
                ch = ch_g
            else:
                csum = np.cumsum(sc, axis=1)
                csum /= np.maximum(csum[:, -1:], 1e-300)             # rows normalised to [0, 1]
                csum += ar[:, None]                                  # ... and offset so one search serves all ants
                ch_s = np.minimum(np.searchsorted(csum.ravel(), rng.random(A) + ar) - ar * O, O - 1)
                ch = np.where(rng.random(A) < q0, ch_g, ch_s) if q0 > 0.0 else ch_s
                bad = sc[ar, ch] <= 0.0
                ch[bad] = ch_g[bad]
            if record:
                rec_base[step] = np.concatenate([base_c, base_n.reshape(A, G * n)], axis=1)
                rec_cur[step], rec_has[step], rec_ch[step], rec_act[step] = cur, has, ch, act
            isnew = act & (ch >= n)
            j = ch % n
            gnew = np.where(isnew, (ch - n) // n, grp)
            cont = act & ~isnew
            # ---- close the open routes of ants that start a new one
            cl = np.nonzero(isnew & has)[0]
            if len(cl):
                if xi > 0.0:
                    PHen[cur[cl]] = (1.0 - xi) * PHen[cur[cl]] + xi * tau0
                close(cl, b[cl], fr[cl])
            nw = np.nonzero(isnew)[0]
            if len(nw):
                gn = gnew[nw]
                t[nw] = 0.0
                rem[nw] = CAP[self.g_cls[gn]]
                r_dist[nw] = 0.0
                r_w[nw] = 0.0
                r_q[nw] = 0.0
                used[nw, gn] += 1
                grp[nw] = gn
                has[nw] = True
                if xi > 0.0:
                    PHst[gn, j[nw]] = (1.0 - xi) * PHst[gn, j[nw]] + xi * tau0
            co = np.nonzero(cont)[0]
            if len(co) and xi > 0.0:
                PHcc[cur[co], j[co]] = (1.0 - xi) * PHcc[cur[co], j[co]] + xi * tau0
            # ---- move
            ac = np.nonzero(act)[0]
            if len(ac):
                ja = j[ac]
                isn = isnew[ac]
                po = np.where(isn, self.g_dep[grp[ac]], D + cur[ac])
                bm = np.where(isn, 0, b[ac])
                fm = np.where(isn, 0.0, fr[ac])
                ua = self.g_cls[grp[ac]]
                tt = self._lerp(TT, bm, fm, po, D + ja)
                di = self._lerp(DI, bm, fm, po, D + ja)
                dr = self._lerp(DR, bm, fm, po, D + ja)
                fuel[ac] += E_TIME[ua] * tt + E_DRAG[ua] * dr
                r_w[ac] += r_q[ac] * di
                r_dist[ac] += di
                t[ac] += tt + C.SERVICE_S
                rem[ac] -= self.demand[ja]
                r_q[ac] += self.demand[ja]
                unv[ac, ja] = False
                cur[ac] = ja
                seq_j[ac, step] = ja
                seq_g[ac, step] = grp[ac]
                seq_new[ac, step] = isn
        op = np.nonzero(has)[0]
        if len(op):
            b, fr = self._slot(t)
            close(op, b[op], fr[op])
        unserved = unv.sum(1)
        cost = self.c_fuel * fuel + self.c_driver * dur + fixed + C.UNSERVED_PENALTY * unserved
        out = dict(cost=cost, fuel=fuel, dur=dur, dist=dist, fixed=fixed, nveh=nveh, maxdur=maxdur,
                   unserved=unserved, seq_j=seq_j, seq_g=seq_g, seq_new=seq_new)
        if record:
            out.update(rec_base=rec_base, rec_cur=rec_cur, rec_has=rec_has, rec_ch=rec_ch, rec_act=rec_act)
        return out

    # ------------------------------------------------------------------ solutions
    @staticmethod
    def routes_of(res, a):
        """List of (group, [customer indices]) for ant a."""
        routes = []
        for j, g, new in zip(res["seq_j"][a], res["seq_g"][a], res["seq_new"][a]):
            if j < 0:
                continue
            if new:
                routes.append((int(g), [int(j)]))
            else:
                routes[-1][1].append(int(j))
        return routes

    def greedy(self):
        """Deterministic nearest-neighbour style construction (argmax of the visibility)."""
        res = self.construct(self.new_trails(), np.random.default_rng(0), 1, alpha=0.0, q0=1.0)
        return self.routes_of(res, 0), float(res["cost"][0])

    def reference_cost(self):
        if self._ref is None:
            self._ref = self.greedy()[1]
        return self._ref

    @staticmethod
    def _arcs(routes):
        """Index arrays of the trails used by a plan: (i, j) customer arcs,
        (g, j) start arcs and route-end customers."""
        ci, cj, sg, sj, en = [], [], [], [], []
        for g, seq in routes:
            sg.append(g)
            sj.append(seq[0])
            en.append(seq[-1])
            ci.extend(seq[:-1])
            cj.extend(seq[1:])
        return (np.array(ci, dtype=np.int64), np.array(cj, dtype=np.int64),
                np.array(sg, dtype=np.int64), np.array(sj, dtype=np.int64), np.array(en, dtype=np.int64))

    def run(self, n_iters=C.ACO["n_iters"], n_ants=C.ACO["n_ants"], alpha=C.ACO["alpha"], q0=C.ACO["q0"],
            rho=C.ACO["rho"], xi=C.ACO["xi"], tau0=C.ACO["tau0"], tau_min=C.ACO["tau_min"],
            bsf_every=C.ACO["bsf_every"], update=C.ACO["update"], deposit=C.ACO["deposit"], seed=0,
            time_limit=None, checkpoints=()):
        """Ant colony optimisation of the fleet plan.

        update = "mmas": all trails evaporate, tau <- max(tau_min, (1 - rho) tau); the
                 arcs of the iteration-best plan (of the best-so-far plan every
                 `bsf_every`-th iteration) receive tau <- min(tau0, tau + rho tau0).
        update = "acs" : local update tau <- (1 - xi) tau + xi tau0 on every arc an
                 ant uses, global update tau <- (1 - rho) tau + rho Delta on the arcs
                 of the best-so-far plan only, Delta = deposit * J_greedy / J_best.

        Returns the best plan, its planning cost and the convergence history
        (best-so-far cost and elapsed seconds after every iteration)."""
        rng = np.random.default_rng([C.SEED, seed])
        t_start = time.perf_counter()
        PH = self.new_trails(tau0)
        acs = update == "acs" and alpha > 0
        ref = self.reference_cost() if acs else 1.0
        best, best_routes = np.inf, None
        hist_best, hist_iter, hist_time = [], [], []
        snaps = {}
        for it in range(n_iters):
            res = self.construct(PH, rng, n_ants, alpha=alpha, q0=q0, xi=xi if acs else 0.0, tau0=tau0)
            a = int(np.argmin(res["cost"]))
            it_routes = self.routes_of(res, a)
            if res["cost"][a] < best:
                best = float(res["cost"][a])
                best_routes = it_routes
            if alpha > 0:
                if acs:
                    ci, cj, sg, sj, en = self._arcs(best_routes)
                    delta = deposit * ref / best
                    PH[0][ci, cj] = (1.0 - rho) * PH[0][ci, cj] + rho * delta
                    PH[1][sg, sj] = (1.0 - rho) * PH[1][sg, sj] + rho * delta
                    PH[2][en] = (1.0 - rho) * PH[2][en] + rho * delta
                else:
                    ci, cj, sg, sj, en = self._arcs(best_routes if (it + 1) % bsf_every == 0 else it_routes)
                    for T in PH:
                        T *= 1.0 - rho
                    PH[0][ci, cj] += rho * tau0
                    PH[1][sg, sj] += rho * tau0
                    PH[2][en] += rho * tau0
                    for T in PH:
                        np.clip(T, tau_min, tau0, out=T)
            hist_iter.append(float(res["cost"][a]))
            hist_best.append(best)
            hist_time.append(time.perf_counter() - t_start)
            if it + 1 in checkpoints:
                snaps[it + 1] = [(g, list(seq)) for g, seq in best_routes]
            if time_limit is not None and hist_time[-1] >= time_limit:
                break
        return dict(routes=best_routes, cost=best, hist_best=np.array(hist_best),
                    hist_iter=np.array(hist_iter), hist_time=np.array(hist_time), trails=PH, snaps=snaps)


# -------------------------------------------------------------------------- exact evaluation
def evaluate(net, inst, ten_plan, routes, ve_real, vff_edge=None):
    """Execute a plan under the realised edge speeds `ve_real` (list per edge of
    hourly speeds).  Each leg follows the path that the planner selected for the
    departure slot closest to the realised departure time."""
    from .network import path_from_pred, traverse

    if not hasattr(net, "edge_id"):
        net.edge_id = {(int(s), int(d)): e for e, (s, d) in enumerate(zip(net.e_src, net.e_dst))}
    term = inst.terminals
    D, B = inst.D, C.N_SLOTS
    tot = dict(fuel=0.0, dur=0.0, dist=0.0, fixed=0.0, travel=0.0, ff_time=0.0, dist_cong=0.0,
               dist_mod=0.0, overtime=0.0, n_late=0, maxdur=0.0, nveh=len(routes), served=0)
    lo, hi = C.CONG_THRESHOLDS
    per_route = []
    for g, seq in routes:
        u = int(inst.g_cls[g])
        dep = int(inst.g_dep[g])
        load = float(inst.demand[seq].sum())
        stops = [dep] + [D + j for j in seq] + [dep]
        t, fuel, dist = 0.0, 0.0, 0.0
        for k in range(len(stops) - 1):
            p, q = stops[k], stops[k + 1]
            b = min(int(round(t / C.SLOT_S)), B - 1)
            path = path_from_pred(ten_plan.PRED[b, p], int(term[p]), int(term[q]))
            lt, ld, ldr = 0.0, 0.0, 0.0
            for a_, b_ in zip(path[:-1], path[1:]):
                e = net.edge_id[(a_, b_)]
                length = float(net.e_len[e])
                tt, dg = traverse(length, t + lt, ve_real[e])
                if vff_edge is not None:
                    tot["ff_time"] += length / vff_edge[e]
                    ratio = (length / tt) / vff_edge[e]
                    if ratio < lo:
                        tot["dist_cong"] += length
                    elif ratio < hi:
                        tot["dist_mod"] += length
                lt += tt
                ld += length
                ldr += dg
            fuel += E_TIME[u] * lt + E_MASS[u] * (CURB[u] + load) * ld + E_DRAG[u] * ldr
            dist += ld
            t += lt
            tot["travel"] += lt
            if k < len(seq):
                t += C.SERVICE_S
                load -= float(inst.demand[seq[k]])
        tot["fuel"] += fuel
        tot["dist"] += dist
        tot["dur"] += t
        tot["fixed"] += FIXED[u]
        tot["maxdur"] = max(tot["maxdur"], t)
        tot["served"] += len(seq)
        if t > C.T_MAX_S + 1e-6:
            tot["overtime"] += t - C.T_MAX_S
            tot["n_late"] += 1
        per_route.append(dict(group=g, n=len(seq), dur=t, dist=dist, fuel=fuel))
    tot["cost"] = C.C_FUEL * tot["fuel"] + C.C_DRIVER * tot["dur"] + tot["fixed"]
    tot["co2"] = tot["fuel"] * C.CO2_KG_PER_L
    tot["routes"] = per_route
    return tot
