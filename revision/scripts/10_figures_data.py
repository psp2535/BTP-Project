"""Figures that describe the data, the fuel model, the forecaster and the embedding."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figstyle as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from lgaco import config as C  # noqa: E402
from lgaco.emissions import CLASSES  # noqa: E402
from lgaco.forecast import TrafficStats  # noqa: E402
from lgaco.instance import depot_nodes  # noqa: E402
from lgaco.network import load_network  # noqa: E402

F.setup()
net = load_network()
agg = np.load(os.path.join(C.CACHE_DIR, "aggregate.npz"))
st = TrafficStats(net, C.DEV_DAYS)
seq = LinearSegmentedColormap.from_list("seq", F.SEQ)


# ------------------------------------------------------------------ Fig: study area and speeds
def fig_study_area():
    fig, axs = plt.subplots(1, 2, figsize=(F.COL2, 2.75), gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.42))
    ax = axs[0]
    lat0, lon0, lat1, lon1 = C.BBOX
    grid = np.full((C.N_ROWS, C.N_COLS), np.nan)
    grid[net.rc[:, 0], net.rc[:, 1]] = st.v_static * 3.6
    im = ax.imshow(grid, origin="lower", extent=(lon0, lon1, lat0, lat1), cmap=seq, aspect=1.0 / np.cos(np.deg2rad(39.9)),
                   vmin=15, vmax=50)
    for k in range(C.N_COLS + 1):
        ax.axvline(lon0 + k * (lon1 - lon0) / C.N_COLS, color="#ffffff", lw=0.3)
        ax.axhline(lat0 + k * (lat1 - lat0) / C.N_ROWS, color="#ffffff", lw=0.3)
    dep = depot_nodes(net, 4)
    ax.scatter(net.lon[dep], net.lat[dep], marker="*", s=70, color=F.ORANGE, edgecolor="white", linewidth=0.6, zorder=5,
               label="Depots ($D=4$)")
    ax.set_facecolor("#f3f3f3")
    ax.grid(False)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Mean daytime speed (km/h)")
    cb.outline.set_visible(False)
    ax.legend(loc="lower left", handletextpad=0.2, borderpad=0.2)
    F.panel(ax, "a", f"{net.N} active cells of the 30 × 30 grid")

    ax = axs[1]
    d = agg["dist"][:, :, net.rc[:, 0], net.rc[:, 1]].sum(-1)
    t = agg["time"][:, :, net.rc[:, 0], net.rc[:, 1]].sum(-1)
    v = np.where(t > 0, d / np.maximum(t, 1e-9) * 3.6, np.nan)
    hours = np.arange(24)
    for day in range(C.N_DAYS):
        ok = np.array([C.FIRST_VALID_ABS_HOUR <= day * 24 + h <= C.LAST_VALID_ABS_HOUR for h in hours])
        hol = day >= 4
        ax.plot(hours[ok] + 0.5, v[day][ok], color=F.ORANGE if hol else F.BLUE, lw=1.2, ls="--" if hol else "-",
                marker="s" if hol else "o", ms=2.3, alpha=0.9)
    ax.plot([], [], color=F.BLUE, marker="o", ms=2.3, label="Feb 2–5 (before the holiday)")
    ax.plot([], [], color=F.ORANGE, ls="--", marker="s", ms=2.3, label="Feb 6–8 (Spring Festival holiday)")
    for h, name in ((8, "08:00"), (12, "12:00"), (16, "16:00")):
        ax.axvline(h, color=F.INK2, lw=0.6, ls=":")
        ax.text(h + 0.15, 33.6, name, fontsize=6.5, color=F.INK2, va="top")
    ax.set_xlim(0, 24)
    ax.set_ylim(16, 34)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Network space-mean speed (km/h)")
    ax.legend(loc="lower left")
    F.panel(ax, "b", "Hourly speed, one line per day")
    F.save(fig, "fig_study_area")


# ------------------------------------------------------------------ Fig: fuel model
def fig_fuel():
    fig, axs = plt.subplots(2, 1, figsize=(F.COL1, 3.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.0], hspace=0.12))
    ax = axs[0]
    v = np.linspace(10, 100, 300)
    for cls, col in zip(CLASSES, (F.BLUE, F.ORANGE)):
        name = {"LDV": "Light duty", "MDV": "Medium duty"}[cls.name]
        ax.plot(v, cls.fuel_per_100km(v, 0.0), color=col, ls="-", label=f"{name}, empty")
        ax.plot(v, cls.fuel_per_100km(v, cls.cap), color=col, ls="--", label=f"{name}, full load")
        vo = cls.optimal_speed_kmh()
        ax.plot([vo], [cls.fuel_per_100km(vo, 0.0)], marker="o", color=col, ms=4.5, mec="white", mew=0.8, zorder=5)
        xt = (13, 15.5) if cls.name == "LDV" else (52, 15.5)
        ax.annotate(f"$v^*$ = {vo:.1f} km/h", (vo, cls.fuel_per_100km(vo, 0.0)), xytext=xt, textcoords="data",
                    fontsize=6.5, color=F.INK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=F.INK2, lw=0.5, shrinkA=1, shrinkB=3))
    ax.set_ylabel("Estimated fuel (L/100 km)")
    ax.set_ylim(12, 72)
    ax.legend(loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.8)
    F.panel(ax, "a", "CMEM fuel intensity at steady speed")
    ax = axs[1]
    sh = agg["speed_hist"].sum((0, 1))
    edges = np.arange(0, 122, 2)
    share = sh / sh.sum() * 100
    ax.bar(edges[:-1] + 1, share, width=1.7, color=F.SEQ[3])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Speed (km/h)")
    ax.set_ylabel("Share of taxi-km (%)")
    F.panel(ax, "b", "Observed T-Drive segment speeds")
    F.save(fig, "fig_fuel_model")


# ------------------------------------------------------------------ Fig: forecasting
def fig_forecast():
    hz = pd.read_csv(os.path.join(C.RESULTS_DIR, "forecast_horizon.csv"))
    conf = json.load(open(os.path.join(C.RESULTS_DIR, "forecast_confusion.json")))
    styles = {"TCFMu (XGBoost)": dict(color=F.BLUE, marker="o", ls="-"),
              "Logistic regression": dict(color=F.AQUA, marker="^", ls="-."),
              "Historical profile": dict(color=F.ORANGE, marker="s", ls="--"),
              "Persistence": dict(color=F.INK2, marker="x", ls=":")}
    fig, axs = plt.subplots(1, 3, figsize=(F.COL2, 2.45), gridspec_kw=dict(width_ratios=[1, 1, 0.82], wspace=0.36))
    for ax, col, lab in ((axs[0], "acc", "Accuracy"), (axs[1], "mae_kmh", "Speed MAE (km/h)")):
        for name, sty in styles.items():
            g = hz[hz.model == name]
            w = g.groupby("horizon").apply(lambda x: np.average(x[col], weights=x.n), include_groups=False)
            ax.plot(w.index, w.values, label=name.replace(" (XGBoost)", ""), **sty)
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_ylabel(lab)
        ax.set_xticks(range(1, 9))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.42, 1.06), handlelength=2.4, columnspacing=1.6)
    F.panel(axs[0], "a", "State accuracy")
    F.panel(axs[1], "b", "Speed read-out error")
    ax = axs[2]
    cm = np.array(conf["TCFMu (XGBoost)"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap=seq, vmin=0, vmax=1)
    ax.grid(False)
    names = ["Free", "Mod.", "Cong."]
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{100 * cmn[i, j]:.0f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if cmn[i, j] > 0.5 else F.INK)
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("Predicted state")
    ax.set_ylabel("Observed state")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    F.panel(ax, "c", "TCFMu confusion (row %)")
    F.save(fig, "fig_forecast")


# ------------------------------------------------------------------ Fig: embedding
def fig_embedding():
    log = json.load(open(os.path.join(C.RESULTS_DIR, "embedding_log.json")))
    emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
    fig, axs = plt.subplots(1, 2, figsize=(F.COL1 * 1.02, 1.9), gridspec_kw=dict(wspace=0.42))
    ax = axs[0]
    ep = np.arange(1, len(log["train_mae"]) + 1)
    ax.plot(ep, log["train_mae"], color=F.BLUE, label="Training pairs")
    ax.plot(ep, log["val_mae"], color=F.ORANGE, ls="--", label="Validation pairs")
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (min)")
    ax.legend(loc="upper right")
    F.panel(ax, "a")
    ax = axs[1]
    t, p = emb["test_true"], emb["test_pred"]
    idx = np.random.default_rng(0).choice(len(t), size=min(1500, len(t)), replace=False)
    ax.scatter(t[idx], p[idx], s=2.5, color=F.BLUE, alpha=0.35, linewidths=0)
    lim = [0, max(t.max(), p.max()) * 1.02]
    ax.plot(lim, lim, color=F.INK2, lw=0.7, ls=":")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Fastest travel time (min)")
    ax.set_ylabel(r"$\|z_u-z_v\|_1$ estimate (min)")
    F.panel(ax, "b")
    F.save(fig, "fig_embedding")


if __name__ == "__main__":
    which = sys.argv[1:] or ["area", "fuel", "forecast", "embedding"]
    if "area" in which:
        fig_study_area()
    if "fuel" in which:
        fig_fuel()
    if "forecast" in which:
        fig_forecast()
    if "embedding" in which:
        fig_embedding()
