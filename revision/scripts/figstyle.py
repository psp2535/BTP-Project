"""Shared figure style (IEEE two-column layout, colour-blind-safe palette)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL1, COL2 = 3.5, 7.16          # IEEE single- and double-column widths (inches)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# one colour and one marker per method, used in every figure
METHOD_STYLE = {
    "Greedy NN": dict(color=INK2, marker="x", ls=":"),
    "Classical ACO": dict(color=ORANGE, marker="s", ls="--"),
    "TD-ACO (profile)": dict(color=YELLOW, marker="v", ls="-."),
    "TD-ACO": dict(color=AQUA, marker="^", ls="-"),
    "LG-ACO": dict(color=BLUE, marker="o", ls="-"),
    "TD-ACO (oracle)": dict(color=VIOLET, marker="D", ls=":"),
}


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "lines.markersize": 4, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name):
    from lgaco import config as C
    os.makedirs(C.FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(C.FIG_DIR, name + ".pdf"))
    fig.savefig(os.path.join(C.FIG_DIR, name + ".png"))
    plt.close(fig)
    print("saved", name)


def panel(ax, letter, title=None):
    ax.set_title(f"({letter})" + (f" {title}" if title else ""), loc="left", fontsize=8, pad=3)
