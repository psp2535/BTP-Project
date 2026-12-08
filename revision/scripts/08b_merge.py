"""Build results/scenarios.csv from the per-instance cache of 08_scenarios.py.

Useful when the scenario run was stopped before all instances were done: every
cached instance is complete (all three scenarios), so the table is consistent.
usage: python 08b_merge.py
"""
import glob
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    from lgaco import config as C
    files = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "scen", "*.pkl")))
    rows = [r for f in files for r in pickle.load(open(f, "rb"))]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "scenarios.csv"), index=False)
    print(len(files), "instances,", len(df), "rows")
    print(df.groupby(["scenario", "n"]).inst.nunique().to_string())
    cols = ["cost", "fuel", "dur", "dist", "nveh", "n_late", "overtime", "served"]
    print(df.groupby(["scenario", "n", "method"])[cols].mean().round(2).to_string())
