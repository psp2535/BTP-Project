"""Smoke test of the network, travel-time, fuel and forecasting modules."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.emissions import CLASSES  # noqa: E402
from lgaco.forecast import TCFMu, TrafficStats, classify, profile_window, realized_window  # noqa: E402
from lgaco.network import load_network, path_from_pred, td_dijkstra, traverse  # noqa: E402

net = load_network()
print("nodes", net.N, "edges", net.E, "edge length m min/med/max",
      net.e_len.min().round(0), np.median(net.e_len).round(0), net.e_len.max().round(0))
obs = ~np.isnan(net.obs_speed)
print("observed cell-hours", obs.sum(), "of", obs.size, "share", obs.mean().round(3))

# ---- fuel model
for c in CLASSES:
    print(c.name, "v* km/h", round(c.optimal_speed_kmh(), 2),
          "L/100km empty at 10/20/30/50/80:", np.round(c.fuel_per_100km([10, 20, 30, 50, 80]), 2),
          "full at 30:", np.round(c.fuel_per_100km(30, c.cap), 2))

# ---- traverse: FIFO and consistency
rng = np.random.default_rng(0)
viol = 0
for _ in range(2000):
    ve = list(rng.uniform(1.0, 15.0, size=6))
    L = rng.uniform(500, 60000)
    t1 = rng.uniform(0, 5 * 3600)
    t2 = t1 + rng.uniform(0, 1800)
    a1 = t1 + traverse(L, t1, ve)[0]
    a2 = t2 + traverse(L, t2, ve)[0]
    if a2 < a1 - 1e-6:
        viol += 1
print("FIFO violations", viol)
tt, dg = traverse(10000.0, 3000.0, [10.0, 5.0, 5.0])
print("traverse check", tt, "expected", 600 + 4000 / 5.0, "drag", dg, "expected", 6000 * 100 + 4000 * 25)

# ---- TD Dijkstra
stats = TrafficStats(net, [0, 1, 2])
a = 3 * 24 + 8                                   # issued after 08:00-09:00 on Feb 5
ve = net.edge_speed(realized_window(net, a))
ve_l = ve.tolist()
t0 = time.time()
for s in range(20):
    tt, di, dr, pred = td_dijkstra(net, s, 0.0, ve_l)
print("td_dijkstra ms per source", round((time.time() - t0) / 20 * 1000, 2))
print("reachable", np.isfinite(tt).all(), "max tt h", (tt.max() / 3600).round(2), "max dist km", (di.max() / 1000).round(1))
tgt = int(np.argmax(tt))
p = path_from_pred(pred, 19, tgt)
tchk = 0.0
for u, v in zip(p[:-1], p[1:]):
    e = [e for (w, e, _) in net.adj[u] if w == v][0]
    tchk += traverse(net.e_len[e], tchk, ve_l[e])[0]
print("path replay", round(tchk, 3), "label", round(float(tt[tgt]), 3), "hops", len(p) - 1)

# ---- forecasting
print("vff km/h pct 5/50/95", np.round(np.percentile(stats.vff * 3.6, [5, 50, 95]), 1))
cls = stats.cls
for name, days in [("train d0-2", [0, 1, 2]), ("d3", [3]), ("d4", [4]), ("d5", [5]), ("d6", [6])]:
    sel = np.isin(np.arange(168) // 24, days)
    c = cls[:, sel]
    c = c[c >= 0]
    print(name, "class shares", np.round(np.bincount(c, minlength=3) / len(c), 3), "n", len(c))
t0 = time.time()
X, y, r, meta = stats.dataset([0, 1, 2])
print("train samples", X.shape, "build s", round(time.time() - t0, 1), "NaN share", np.isnan(X).mean().round(3))
m = TCFMu(stats).fit(X, y)
Xt, yt, rt, mt = stats.dataset([3])
p = m.proba(Xt)
print("test d3 samples", len(yt), "acc", (p.argmax(1) == yt).mean().round(4))
prof_pred = classify(stats.profile[mt[:, 0], (mt[:, 1] + mt[:, 2]) % 24])
pers = classify(np.where(np.isnan(Xt[:, 0]), stats.profile[mt[:, 0], mt[:, 1] % 24], Xt[:, 0]))
print("profile acc", (prof_pred == yt).mean().round(4), "persistence acc", (pers == yt).mean().round(4))
for k in (1, 2, 4, 8):
    s = mt[:, 2] == k
    print(" k", k, "tcfmu", (p[s].argmax(1) == yt[s]).mean().round(3), "profile", (prof_pred[s] == yt[s]).mean().round(3),
          "persist", (pers[s] == yt[s]).mean().round(3))
vh = m.speed_from_proba(p, mt[:, 0])
vt = rt * stats.vff[mt[:, 0]]
vp = stats.vff[mt[:, 0]] * stats.profile[mt[:, 0], (mt[:, 1] + mt[:, 2]) % 24]
print("speed MAE km/h tcfmu", (np.abs(vh - vt).mean() * 3.6).round(3), "profile", (np.abs(vp - vt).mean() * 3.6).round(3))
w = m.forecast_window(a)
print("forecast window", w.shape, "km/h mean", (w.mean() * 3.6).round(2), "profile mean", (profile_window(stats, a).mean() * 3.6).round(2),
      "realized mean", (realized_window(net, a).mean() * 3.6).round(2))
