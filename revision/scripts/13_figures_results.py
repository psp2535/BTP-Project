"""Figures built from the routing experiments."""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figstyle as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from lgaco import config as C  # noqa: E402

F.setup()
R = C.RESULTS_DIR
seq = LinearSegmentedColormap.from_list("seq", F.SEQ)


def per_instance():
    df = pd.read_csv(os.path.join(R, "benchmark.csv"))
    num = df.select_dtypes("number").columns.difference(["n", "day", "iseed", "aco_seed"])
    return df.groupby(["inst", "n", "day", "period", "method"])[list(num)].mean().reset_index()


# ------------------------------------------------------------------ convergence
def fig_convergence():
    cur = np.load(os.path.join(R, "benchmark_curves.npz"))
    keys = list(cur.keys())
    methods = ["TD-ACO", "TD-ACO-CA", "LG-ACO", "TD-ACO no-pheromone", "LG-ACO no-pheromone"]
    labels = {"TD-ACO": "TD-ACO", "TD-ACO-CA": "TD-ACO-CA", "LG-ACO": "LG-ACO",
              "TD-ACO no-pheromone": "TD-ACO, no trails", "LG-ACO no-pheromone": "LG-ACO, no trails"}
    sty = {"TD-ACO": dict(color=F.AQUA, ls="-"), "TD-ACO-CA": dict(color=F.ORANGE, ls="-"), "LG-ACO": dict(color=F.BLUE, ls="-"),
           "TD-ACO no-pheromone": dict(color=F.AQUA, ls=":"), "LG-ACO no-pheromone": dict(color=F.BLUE, ls=":")}
    sizes = sorted({int(k.split("_n")[1].split("_")[0]) for k in keys})
    fig, axs = plt.subplots(1, len(sizes), figsize=(F.COL2, 2.25), sharey=False, gridspec_kw=dict(wspace=0.28))
    for ax, n, letter in zip(np.atleast_1d(axs), sizes, "abc"):
        names = sorted({k.split("|")[0] for k in keys if f"_n{n}_" in k})
        for m in methods:
            rel = []
            for name in names:
                ref = [cur[k][0][-1] for k in keys if k.startswith(name + "|TD-ACO|")]
                ks = [k for k in keys if k.startswith(f"{name}|{m}|")]
                if not ref or not ks:
                    continue
                rel.append(np.mean([cur[k][0] for k in ks], axis=0) / np.mean(ref))
            if not rel:
                continue
            rel = 100.0 * (np.array(rel) - 1.0)
            x = np.arange(1, rel.shape[1] + 1)
            ax.plot(x, rel.mean(0), label=labels[m], lw=1.4, **sty[m])
            if "no-pheromone" not in m:
                lo, hi = np.percentile(rel, [25, 75], axis=0)
                ax.fill_between(x, lo, hi, color=sty[m]["color"], alpha=0.13, lw=0)
        ax.axhline(0, color=F.INK2, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 25, 50, 100], ["1", "2", "5", "10", "25", "50", "100"])
        ax.minorticks_off()
        ax.set_xlabel("Iteration (20 ants each)")
        F.panel(ax, letter, f"$n$ = {n}")
    np.atleast_1d(axs)[0].set_ylabel("Best-so-far planning cost\nabove TD-ACO at 100 it. (%)")
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), handlelength=2.6, columnspacing=1.5)
    F.save(fig, "fig_convergence")


# ------------------------------------------------------------------ where the gain comes from: cost components and fleet mix
def fig_mix():
    mix = json.load(open(os.path.join(R, "analysis.json")))["mix"]
    methods = ["TD-ACO", "TD-ACO-CA", "LG-ACO"]
    sizes = sorted({int(k.split("|")[0]) for k in mix})
    # drawn at single-column width so that the lettering keeps its size in print
    fig, axs = plt.subplots(1, 2, figsize=(F.COL1, 2.0), gridspec_kw=dict(wspace=0.5))
    w = 0.27
    # (a) cost components, stacked, per size
    comps = [("fixed", "Fixed cost", F.SEQ[6]), ("driver_cost", "Driver cost", F.SEQ[4]), ("fuel_cost", "Fuel cost (est.)", F.SEQ[2])]
    ax = axs[0]
    for j, m in enumerate(methods):
        x = np.arange(len(sizes)) + (j - 1) * w
        bottom = np.zeros(len(sizes))
        for c, lab, col in comps:
            v = np.array([mix[f"{n}|{m}"][c] for n in sizes])
            ax.bar(x, v, width=w - 0.03, bottom=bottom, color=col, edgecolor="white", linewidth=0.6,
                   label=lab if j == 0 else None)
            bottom += v
        for xi, b in zip(x, bottom):
            ax.text(xi, b + 0.012 * ax.get_ylim()[1], ["TD", "CA", "LG"][j], ha="center", va="bottom", fontsize=5.5, color=F.INK2, rotation=90)
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_xlabel("Customers $n$")
    ax.set_ylabel("Realized cost (GBP)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", handlelength=1.0, fontsize=6, borderaxespad=0.2, labelspacing=0.3)
    F.panel(ax, "a", "Cost components")
    # (b) vehicles by class
    ax = axs[1]
    for j, m in enumerate(methods):
        x = np.arange(len(sizes)) + (j - 1) * w
        ld = np.array([mix[f"{n}|{m}"]["n_ldv"] for n in sizes])
        md = np.array([mix[f"{n}|{m}"]["n_mdv"] for n in sizes])
        ax.bar(x, md, width=w - 0.03, color=F.VIOLET, edgecolor="white", linewidth=0.6, label="Medium duty" if j == 0 else None)
        ax.bar(x, ld, width=w - 0.03, bottom=md, color=F.YELLOW, edgecolor="white", linewidth=0.6, label="Light duty" if j == 0 else None)
        for xi, b in zip(x, ld + md):
            ax.text(xi, b + 0.1, ["TD", "CA", "LG"][j], ha="center", va="bottom", fontsize=5.5, color=F.INK2, rotation=90)
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_xlabel("Customers $n$")
    ax.set_ylabel("Vehicles used")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", handlelength=1.0, fontsize=6, borderaxespad=0.2, labelspacing=0.3)
    F.panel(ax, "b", "Fleet mix")
    F.save(fig, "fig_mix")


# ------------------------------------------------------------------ paired differences (forest plot)
def fig_paired():
    an = json.load(open(os.path.join(R, "analysis.json")))["paired"]
    rows = [("learned visibility (LG-ACO vs TD-ACO)", "LG-ACO vs TD-ACO"),
            ("time-dependent forecasts (TD-ACO vs Classical ACO)", "TD-ACO vs Classical ACO"),
            ("TCFMu vs historical profile (TD-ACO)", "TCFMu vs profile forecast (TD-ACO)"),
            ("perfect information (oracle vs TCFMu, TD-ACO)", "Oracle vs TCFMu forecast (TD-ACO)"),
            ("coordinates instead of GNN embedding", "Coordinates vs GNN embedding"),
            ("no node-identity inputs", "No node inputs vs GNN embedding"),
            ("pheromone-aware training", "Pheromone-aware vs uniform training"),
            ("TD-ACO without pheromone", "TD-ACO: no trails vs trails"),
            ("LG-ACO without pheromone", "LG-ACO: no trails vs trails")]
    rows = [(k, lab) for k, lab in rows if k in an and an[k]]
    sizes = [("20", F.SEQ[2], "o"), ("50", F.SEQ[4], "s"), ("100", F.SEQ[6], "D")]
    fig, ax = plt.subplots(figsize=(F.COL2 * 0.82, 0.34 * len(rows) + 0.9))
    for r, (k, lab) in enumerate(rows):
        y0 = len(rows) - 1 - r
        for j, (n, col, mk) in enumerate(sizes):
            if n not in an[k]:
                continue
            s = an[k][n]
            y = y0 + 0.24 - 0.24 * j
            ax.plot([s["lo"], s["hi"]], [y, y], color=col, lw=1.3, solid_capstyle="round")
            ax.plot([s["mean"]], [y], marker=mk, color=col, ms=4.2, mec="white", mew=0.6, ls="none",
                    label=f"$n$ = {n}" if r == 0 else None)
    ax.axvline(0, color=F.INK2, lw=0.7)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Paired difference in realized cost (%), first vs second; negative favors the first")
    ax.legend(loc="lower right", ncol=3, handletextpad=0.3, columnspacing=1.0, frameon=True, facecolor="white", edgecolor="none")
    F.save(fig, "fig_paired")


# ------------------------------------------------------------------ example fleet plan
def fig_routes(method="LG-ACO", n=50):
    from lgaco.network import load_network, path_from_pred
    net = load_network()
    sols = pickle.load(open(os.path.join(R, "benchmark_solutions.pkl"), "rb"))
    name = [k for k in sols if f"_n{n}_" in k and k.startswith("d3_morning")][0]
    S = sols[name]
    inst = S["_inst"]
    term = inst.terminals
    cols = [F.BLUE, F.ORANGE, F.AQUA, F.VIOLET]
    used = np.concatenate([inst.cust, inst.depots])
    x0, x1 = net.lon[used].min() - 0.03, net.lon[used].max() + 0.03
    y0, y1 = net.lat[used].min() - 0.03, net.lat[used].max() + 0.03
    asp = 1.0 / np.cos(np.deg2rad(39.9))
    w_ax = F.COL2 * 0.47
    fig, axs = plt.subplots(1, 2, figsize=(F.COL2, w_ax * (y1 - y0) * asp / (x1 - x0) + 0.55), gridspec_kw=dict(wspace=0.04))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.07)
    for ax, m, letter in zip(axs, ("TD-ACO", method), "ab"):
        pred = S["_pred"]["static" if m == "Classical ACO" else "tcfmu"]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.scatter(net.lon, net.lat, s=3, color="#dddddd", zorder=1, linewidths=0)
        for g, seq in S[m]:
            d = int(inst.g_dep[g])
            stops = [d] + [inst.D + j for j in seq] + [d]
            xs, ys = [], []
            for a, b in zip(stops[:-1], stops[1:]):
                path = path_from_pred(pred[0, a], int(term[a]), int(term[b]))
                xs += list(net.lon[path])
                ys += list(net.lat[path])
            ax.plot(xs, ys, color=cols[d], lw=1.1, ls="-" if inst.g_cls[g] == 0 else "--", alpha=0.9, zorder=2)
            ax.scatter(net.lon[inst.cust[seq]], net.lat[inst.cust[seq]], s=11, color=cols[d], edgecolor="white", linewidth=0.4, zorder=3)
        ax.scatter(net.lon[inst.depots], net.lat[inst.depots], marker="*", s=95, c=cols[:inst.D], edgecolor=F.INK, linewidth=0.5, zorder=4)
        ax.set_aspect(1.0 / np.cos(np.deg2rad(39.9)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        nv = len(S[m])
        nm = sum(int(inst.g_cls[g]) for g, _ in S[m])
        F.panel(ax, letter, f"{m}: {nv} vehicles ({nv - nm} light, {nm} medium)")
    axs[0].plot([], [], color=F.INK2, lw=1.1, ls="-", label="light-duty route")
    axs[0].plot([], [], color=F.INK2, lw=1.1, ls="--", label="medium-duty route")
    axs[0].scatter([], [], marker="*", s=60, color="white", edgecolor=F.INK, linewidth=0.5, label="depot (color = depot of the route)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    F.save(fig, "fig_routes")


# ------------------------------------------------------------------ value of information by day
def fig_information():
    inst = per_instance()
    methods = ["Classical ACO", "TD-ACO (profile)", "TD-ACO", "LG-ACO"]
    labels = {"Classical ACO": "Static speeds", "TD-ACO (profile)": "Historical profile", "TD-ACO": "TCFMu forecast",
              "LG-ACO": "TCFMu + learned visibility"}
    days = [(3, "Feb 5\n(pre-holiday)"), (4, "Feb 6\n(holiday eve)"), (5, "Feb 7\n(holiday)"), (6, "Feb 8\n(holiday)")]
    fig, ax = plt.subplots(figsize=(F.COL1, 2.3))
    w = 0.19
    for j, m in enumerate(methods):
        vals, errs = [], []
        for d, _ in days:
            g = inst[inst.day == d]
            piv = g.pivot(index="inst", columns="method", values="cost")
            rel = 100 * (piv[m] - piv["TD-ACO (oracle)"]) / piv["TD-ACO (oracle)"]
            vals.append(rel.mean())
            errs.append(1.96 * rel.std(ddof=1) / np.sqrt(len(rel)))
        x = np.arange(len(days)) + (j - 1.5) * w
        st = F.METHOD_STYLE[m]
        ax.bar(x, vals, width=w - 0.025, color=st["color"], label=labels[m])
        ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor=F.INK, elinewidth=0.6, capsize=1.2)
    ax.axhline(0, color=F.INK2, lw=0.6)
    ax.set_xticks(range(len(days)), [lab for _, lab in days])
    ax.set_ylabel("Realized cost above the\noracle-information plan (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=1, handlelength=1.2)
    F.save(fig, "fig_information")


# ------------------------------------------------------------------ ACO parameter study
def fig_sensitivity():
    df = pd.read_csv(os.path.join(R, "tune_aco_a.csv"))
    df["rel"] = 100 * (df["c100"] / df["greedy"] - 1)
    df["variant"] = np.where(df.get("alpha", pd.Series(np.nan, index=df.index)).fillna(1.0) == 0.0, "no trails",
                             df["update"].astype(str) + np.where(df["update"] == "mmas", " " + df["rho"].astype(str), ""))
    variants = [v for v in df.variant.unique()]
    titles = {"no trails": "No trails", "mmas 0.1": r"MMAS, $\rho$ = 0.1", "mmas 0.2": r"MMAS, $\rho$ = 0.2",
              "acs": "ACS, local update"}
    fig, axs = plt.subplots(1, len(variants), figsize=(F.COL2, 1.9), gridspec_kw=dict(wspace=0.15))
    vmax = np.nanpercentile(np.abs(df.groupby(["variant", "beta", "q0"]).rel.mean()), 98)
    div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a6a6", "#dc3c3d"])
    for ax, v, letter in zip(axs, variants, "abcdefgh"):
        g = df[df.variant == v].groupby(["beta", "q0"]).rel.mean().unstack()
        ax.imshow(g.values, cmap=div, vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax.text(j, i, f"{g.values[i, j]:+.1f}", ha="center", va="center", fontsize=6.5, color=F.INK)
        if v == "mmas 0.2":   # the selected setting
            i, j = list(g.index).index(C.ACO["beta"]), list(g.columns).index(C.ACO["q0"])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=F.INK, lw=1.3))
        ax.set_xticks(range(g.shape[1]), [f"{c:g}" for c in g.columns])
        ax.set_yticks(range(g.shape[0]), [f"{r:g}" for r in g.index] if ax is axs[0] else [])
        ax.set_xlabel("$q_0$")
        ax.grid(False)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        F.panel(ax, letter, titles.get(v, v))
    axs[0].set_ylabel(r"$\beta$")
    F.save(fig, "fig_sensitivity")


# ------------------------------------------------------------------ training curves
def fig_training():
    files = {"gnn": ("GNN embedding (LG-ACO)", F.BLUE, "-"), "coord": ("Coordinates", F.ORANGE, "--"),
             "nofeat": ("No node input", F.INK2, ":"), "gnnph": ("Trail-aware training", F.AQUA, "-.")}
    fig, axs = plt.subplots(2, 1, figsize=(F.COL1, 3.3), sharex=True, gridspec_kw=dict(hspace=0.32))
    for v, (lab, col, ls) in files.items():
        for sd in range(5):
            p = os.path.join(R, f"train_{v}_s{sd}.csv")
            if not os.path.exists(p):
                continue
            r = pd.read_csv(p)
            axs[0].plot(r.step, 100 * (r.val_sample - 1), color=col, ls=ls, lw=1.2, label=lab if sd == 0 else None)
            axs[1].plot(r.step, 100 * (r.val_aco10 - 1), color=col, ls=ls, lw=1.2)
    axs[0].axhline(0, color=F.INK2, lw=0.6)
    F.panel(axs[0], "a", "Mean cost of sampled plans (uniform trails)")
    F.panel(axs[1], "b", "Best plan after 10 colony iterations")
    axs[1].set_xlabel("REINFORCE update")
    fig.supylabel("Validation cost relative to greedy (%)", fontsize=8, x=-0.03)
    h_, l_ = axs[0].get_legend_handles_labels(); axs[1].legend(h_, l_, loc="upper right")
    F.save(fig, "fig_training")


# ------------------------------------------------------------------ scalability
def fig_scalability():
    df = pd.read_csv(os.path.join(R, "scalability.csv")).groupby("n").mean().reset_index()
    fig, ax = plt.subplots(figsize=(F.COL1, 2.1))
    ax.plot(df.n, df.t_tensors, color=F.ORANGE, marker="s", ls="--", label="TD cost tensors")
    ax.plot(df.n, df.t_td_aco, color=F.AQUA, marker="^", ls="-", label="TD-ACO, 100 iterations")
    ax.plot(df.n, df.t_lg_aco, color=F.BLUE, marker="o", ls="-", label="LG-ACO, 100 iterations")
    ax.plot(df.n, df.t_infer, color=F.INK2, marker="x", ls=":", label="Visibility network (one pass)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(df.n, [str(int(v)) for v in df.n])
    ax.minorticks_off()
    ax.set_xlabel("Customers $n$")
    ax.set_ylabel("Wall-clock time (s)")
    ax.legend(loc="upper left")
    F.save(fig, "fig_scalability")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["convergence", "mix", "paired", "routes", "information", "sensitivity", "training", "scalability"]
    for name in todo:
        try:
            globals()["fig_" + name]()
        except FileNotFoundError as e:
            print("skip", name, e)
