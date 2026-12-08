"""Step 1 - aggregate the complete T-Drive release to cell-hour statistics.

Usage:  python revision/scripts/01_build_data.py [--workers 6]
Output: revision/cache/aggregate.npz
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lgaco import config as C  # noqa: E402
from lgaco.data import aggregate_files, merge_aggregates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(C.RAW_DIR, "*.txt")))
    print(f"raw taxi files: {len(files)}")
    chunks = [files[i::96] for i in range(96)]
    t0 = time.time()
    parts = Parallel(n_jobs=args.workers, verbose=5)(delayed(aggregate_files)(ch) for ch in chunks)
    agg = merge_aggregates(parts)
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(C.CACHE_DIR, "aggregate.npz"), n_files=len(files), **agg)
    names = ["raw points", "points in box", "admissible pairs", "kept segments",
             "dropped (parked)", "dropped (too fast)"]
    for n, v in zip(names, agg["counts"]):
        print(f"{n:>22s}: {int(v):,}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
