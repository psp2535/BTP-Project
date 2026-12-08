"""Grid road network, speed fields and time-dependent shortest paths.

Network model
-------------
* Nodes are the *active* grid cells (cells whose daytime hours are observed
  on at least ACTIVE_MIN_COVERAGE of the cell-hours), restricted to the largest
  8-connected component.
* A directed edge joins every pair of 8-neighbouring active cells.  Its length
  is the great-circle distance between the two centroids and its speed at time
  t is the harmonic mean of the two cell speeds (half of the edge lies in each).
* Speeds are piecewise constant per hour.  Travel times follow the speed model
  of Ichoua, Gendreau and Potvin (2003): a vehicle that is still on an edge when
  the hour changes continues at the new speed, which guarantees FIFO.
* Under FIFO the time-dependent fastest path is found exactly by a
  label-setting (Dijkstra-type) algorithm (Dreyfus, 1969).
"""
from __future__ import annotations

import heapq
import os

import numpy as np

from . import config as C
from .data import cell_centroids, haversine_m


class Network:
    """Static topology of the study area plus the observed cell-hour speeds."""

    def __init__(self, agg):
        dist, tim, nseg = agg["dist"], agg["time"], agg["nseg"]
        self.points = agg["points"]
        obs = nseg >= C.MIN_OBS_CELL_HOUR
        hours = [(d, h) for d in range(C.N_DAYS) for h in C.DAYTIME_HOURS
                 if C.FIRST_VALID_ABS_HOUR <= d * 24 + h <= C.LAST_VALID_ABS_HOUR]
        cov = np.mean([obs[d, h] for d, h in hours], axis=0)
        active = self._largest_component(cov >= C.ACTIVE_MIN_COVERAGE)
        self.active_mask = active
        self.rc = np.argwhere(active)                     # (N, 2) row, col of every node
        self.N = len(self.rc)
        self.node_of = -np.ones((C.N_ROWS, C.N_COLS), dtype=np.int64)
        self.node_of[self.rc[:, 0], self.rc[:, 1]] = np.arange(self.N)
        lat, lon = cell_centroids()
        self.lat = lat[self.rc[:, 0], self.rc[:, 1]]
        self.lon = lon[self.rc[:, 0], self.rc[:, 1]]
        self.weight = self.points[self.rc[:, 0], self.rc[:, 1]]

        # observed space-mean speed (m/s) per node and absolute hour, NaN if unobserved
        v = np.where(obs, dist / np.maximum(tim, 1e-9), np.nan)          # (days, hours, R, C)
        v = v[:, :, self.rc[:, 0], self.rc[:, 1]]                         # (days, hours, N)
        self.obs_speed = v.reshape(C.N_DAYS * C.N_HOURS, self.N).T.copy()  # (N, 168)
        self.obs_count = nseg[:, :, self.rc[:, 0], self.rc[:, 1]].reshape(
            C.N_DAYS * C.N_HOURS, self.N).T.copy()
        ah = np.arange(C.N_DAYS * C.N_HOURS)
        self.obs_speed[:, (ah < C.FIRST_VALID_ABS_HOUR) | (ah > C.LAST_VALID_ABS_HOUR)] = np.nan

        # directed edges between 8-neighbours
        src, dst = [], []
        for u, (r, c) in enumerate(self.rc):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < C.N_ROWS and 0 <= cc < C.N_COLS and self.node_of[rr, cc] >= 0:
                        src.append(u)
                        dst.append(self.node_of[rr, cc])
        self.e_src = np.array(src)
        self.e_dst = np.array(dst)
        self.E = len(src)
        self.e_len = haversine_m(self.lat[self.e_src], self.lon[self.e_src],
                                 self.lat[self.e_dst], self.lon[self.e_dst])
        # adjacency lists for the pure-Python label-setting search
        self.adj = [[] for _ in range(self.N)]
        for e in range(self.E):
            self.adj[src[e]].append((dst[e], e, float(self.e_len[e])))

    @staticmethod
    def _largest_component(mask):
        seen = np.zeros_like(mask, dtype=bool)
        best = None
        for r0, c0 in np.argwhere(mask):
            if seen[r0, c0]:
                continue
            comp, stack = [], [(r0, c0)]
            seen[r0, c0] = True
            while stack:
                r, c = stack.pop()
                comp.append((r, c))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if (0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1]
                                and mask[rr, cc] and not seen[rr, cc]):
                            seen[rr, cc] = True
                            stack.append((rr, cc))
            if best is None or len(comp) > len(best):
                best = comp
        out = np.zeros_like(mask, dtype=bool)
        for r, c in best:
            out[r, c] = True
        return out

    # ------------------------------------------------------------------ speed fields
    def filled_speed(self):
        """Observed speeds with unobserved cell-hours filled by linear interpolation
        in time (per cell).  Used only as *ground truth* for evaluation."""
        if not hasattr(self, "_filled"):
            out = self.obs_speed.copy()
            x = np.arange(out.shape[1])
            valid_range = (x >= C.FIRST_VALID_ABS_HOUR) & (x <= C.LAST_VALID_ABS_HOUR)
            for i in range(self.N):
                ok = ~np.isnan(out[i])
                out[i] = np.interp(x, x[ok], out[i, ok])
            out[:, ~valid_range] = np.nan
            self._filled = out
        return self._filled

    def edge_speed(self, node_speed):
        """Edge speeds (E, K) from node speeds (N, K): harmonic mean of the endpoints."""
        a = node_speed[self.e_src]
        b = node_speed[self.e_dst]
        return 2.0 * a * b / (a + b)


def load_network():
    agg = np.load(os.path.join(C.CACHE_DIR, "aggregate.npz"))
    return Network(agg)


# ---------------------------------------------------------------------- travel-time model
def traverse(length, t, ve):
    """Traverse an edge of `length` metres entering at time `t` (seconds from the
    start of the speed window) with hourly speeds `ve` (m/s; the last value
    persists).  Returns (travel time, sum of d*v^2 over the constant-speed
    pieces).  The second value feeds the aerodynamic term of the fuel model."""
    last = len(ve) - 1
    k = int(t // 3600.0)
    if k >= last:
        v = ve[last]
        return length / v, length * v * v
    v = ve[k]
    t_end = (k + 1) * 3600.0
    reach = v * (t_end - t)
    if reach >= length:
        return length / v, length * v * v
    tt = t_end - t
    drag = reach * v * v
    rem = length - reach
    k += 1
    while True:
        if k >= last:
            v = ve[last]
            return tt + rem / v, drag + rem * v * v
        v = ve[k]
        step = v * 3600.0
        if step >= rem:
            return tt + rem / v, drag + rem * v * v
        tt += 3600.0
        drag += step * v * v
        rem -= step
        k += 1


def td_dijkstra(net, source, t0, edge_speed):
    """Time-dependent label-setting fastest paths from `source` leaving at `t0`
    (seconds from the start of the speed window).

    edge_speed : list (per edge) of lists of hourly speeds in m/s.
    Returns arrays over all nodes: arrival time - t0, path length (m),
    drag sum (sum of d*v^2), predecessor node (-1 for the source)."""
    n = net.N
    arr = [float("inf")] * n
    dist = [0.0] * n
    drag = [0.0] * n
    pred = [-1] * n
    done = [False] * n
    arr[source] = t0
    heap = [(t0, source)]
    adj = net.adj
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        t, u = pop(heap)
        if done[u]:
            continue
        done[u] = True
        du, gu = dist[u], drag[u]
        for v, e, length in adj[u]:
            if done[v]:
                continue
            tt, dg = traverse(length, t, edge_speed[e])
            ta = t + tt
            if ta < arr[v]:
                arr[v] = ta
                dist[v] = du + length
                drag[v] = gu + dg
                pred[v] = u
                push(heap, (ta, v))
    return (np.array(arr) - t0, np.array(dist), np.array(drag), np.array(pred, dtype=np.int16))


def path_from_pred(pred, source, target):
    """Node sequence source..target from a predecessor array."""
    path = [int(target)]
    while path[-1] != source:
        p = int(pred[path[-1]])
        if p < 0:
            raise ValueError("target not reachable from source")
        path.append(p)
    path.reverse()
    return path
