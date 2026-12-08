"""Overall flowchart of the LG-ACO framework (Fig. 1 of the paper)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figstyle as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

F.setup()
FILL = dict(data="#f1f1f1", learn="#dcebfd", opt="#fde6d9", out="#d9f4ee")
EDGE = dict(data="#8a8a8a", learn=F.BLUE, opt=F.ORANGE, out="#009b7d")


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=FILL[kind], ec=EDGE[kind], lw=0.9))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.0, fontweight="bold", color=F.INK)
    ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6.4, color=F.INK, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=F.INK2, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b, f=0.5):
    return (b[0] + f * b[2], b[1] + b[3])


def bottom(b, f=0.5):
    return (b[0] + f * b[2], b[1])


fig, ax = plt.subplots(figsize=(F.COL2, 3.9))
ax.set_xlim(0, 200)
ax.set_ylim(0, 108)
ax.axis("off")

# bands
ax.add_patch(Rectangle((0, 60), 200, 48, fc="#fafafa", ec="none"))
ax.add_patch(Rectangle((0, 0), 200, 51, fc="#fafafa", ec="none"))
ax.text(1.5, 106, "OFFLINE  —  development days (Feb 2–4) only", fontsize=7, color=F.INK2, va="top", fontweight="bold")
ax.text(1.5, 49.3, "ONLINE  —  at dispatch on a test day (Feb 5–8)", fontsize=7, color=F.INK2, va="top", fontweight="bold")

# offline row
b_raw = box(ax, 3, 70, 33, 26, "T-Drive GPS logs", "10,357 taxis\n17.66 M fixes\nFeb 2–8, 2008", "data")
b_agg = box(ax, 42, 70, 38, 26, "Cleaning, gridding", "6.51 M moving segments\n30 × 30 grid, 212 nodes\nhourly cell speeds", "data")
b_gnn = box(ax, 87, 84, 42, 17, "Road-network GNN", r"embedding $z_u$ reconstructs" + "\nnetwork travel times", "learn")
b_tc = box(ax, 87, 63, 42, 17, "TCFMu forecaster", "XGBoost, 3 congestion\nstates, horizons 1–8 h", "learn")
b_pol = box(ax, 136, 70, 44, 26, r"Visibility network $f_\theta$", "REINFORCE on sampled\nfleet plans (development-\nday instances)", "learn")
arrow(ax, right(b_raw), left(b_agg))
arrow(ax, right(b_agg), left(b_gnn), rad=-0.15)
arrow(ax, right(b_agg), left(b_tc), rad=0.15)
arrow(ax, right(b_gnn), (136, 89))
arrow(ax, right(b_tc), (136, 76))

# online row
b_obs = box(ax, 3, 24, 31, 19, "Observed speeds", "up to the\nissue hour", "data")
b_fc = box(ax, 40, 24, 36, 19, "Speed forecast", r"$\hat v = v^{\mathrm{ff}}\sum_c p_c\,\bar r_c$" + "\nnext 8 h, per cell", "learn")
b_td = box(ax, 82, 24, 38, 19, "TD shortest paths", "exact label-setting search;\ntime, distance and drag\ntensors per departure slot", "opt")
b_aco = box(ax, 126, 24, 38, 19, "LG-ACO colony", r"visibility $\eta^{\mathrm{TD}}e^{f_\theta}$" + "\n× pheromone trails,\nfleet-level construction", "opt")
b_plan = box(ax, 170, 24, 28, 19, "Fleet plan", "vehicle–depot,\nallocation,\nsequences", "out")
b_inst = box(ax, 82, 2, 60, 15, "Problem instance", "depots, vehicle groups (depot × class),\ncustomers, demands", "data")
b_eval = box(ax, 156, 2, 42, 15, "Evaluation", "realised speeds: cost,\nfuel and CO$_2$ estimates", "out")
for a, b in ((b_obs, b_fc), (b_fc, b_td), (b_td, b_aco), (b_aco, b_plan)):
    arrow(ax, right(a), left(b))
arrow(ax, top(b_inst, 0.3), bottom(b_td, 0.5))
arrow(ax, top(b_inst, 0.8), bottom(b_aco, 0.1))
arrow(ax, bottom(b_plan, 0.5), top(b_eval, 0.67))
# offline -> online links (dashed)
arrow(ax, bottom(b_tc, 0.3), top(b_fc, 0.97), rad=0.0, ls="--")
arrow(ax, bottom(b_pol, 0.25), top(b_aco, 0.55), rad=0.0, ls="--")
ax.text(78, 55.5, "refitted on all days\nbefore the test day", fontsize=5.8, color=F.INK2, ha="right", va="center")
ax.text(149.5, 55.5, "trained once, then frozen", fontsize=5.8, color=F.INK2, ha="left", va="center")

F.save(fig, "fig_framework")
