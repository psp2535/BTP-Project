"""Merge the per-instance benchmark caches (results/bench<tag>/*.pkl) into
results/benchmark<tag>.csv, benchmark_curves<tag>.npz and benchmark_solutions<tag>.pkl.

An instance is kept only if the baseline group ("core") and the LG-ACO group ("lg")
are both complete for it, so that all main comparisons are paired over the same
instances; rows of the retrained ablations ("abl") are added where they exist and
their comparisons use the instances they cover.

Cache files of the "core" group written before the correction strength was
introduced call the full-strength learned variants "LG-ACO ..."; they are renamed
to "LG-ACO ... (k=1)" here ("LG-ACO" without suffix is the validation-selected
strength, produced by the "lg" group)."""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lgaco import config as C  # noqa: E402

OLD_CORE = {"LG-ACO": "LG-ACO (k=1)", "LG-ACO no-pheromone": "LG-ACO no-pheromone (k=1)",
            "LG-ACO arcs-only": "LG-ACO arcs-only (k=1)", "LG-ACO start/end-only": "LG-ACO start/end-only (k=1)"}


def merge(tag=""):
    files = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "bench" + tag, "*.pkl")))
    by_group = {}
    for f in files:
        group, rest = os.path.basename(f)[:-4].split("_", 1)
        by_group.setdefault(group, {})[rest] = f
    # the baselines ("core") and LG-ACO ("lg") define the instance set; ablation rows are added where they exist
    required = [g for g in ("core", "lg") if g in by_group] or list(by_group)
    complete = set.intersection(*[set(by_group[g]) for g in required])
    rows, curves, sols = [], {}, {}
    for group, d in by_group.items():
        ren = OLD_CORE if group == "core" else {}
        for rest in sorted(complete):
            if rest not in d:
                continue
            rr, cc, ss = pickle.load(open(d[rest], "rb"))
            for r in rr:
                r = dict(r)
                r["method"] = ren.get(r["method"], r["method"])
                rows.append(r)
            for k, v in cc.items():
                name, m, s = k.split("|")
                curves[f"{name}|{ren.get(m, m)}|{s}"] = v
            if ss is not None:
                name, sd = ss
                sols.setdefault(name, {}).update({ren.get(k, k): v for k, v in sd.items()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, f"benchmark{tag}.csv"), index=False)
    np.savez_compressed(os.path.join(C.RESULTS_DIR, f"benchmark_curves{tag}.npz"), **curves)
    pickle.dump(sols, open(os.path.join(C.RESULTS_DIR, f"benchmark_solutions{tag}.pkl"), "wb"))
    print("groups:", {g: len(d) for g, d in by_group.items()}, "| instances with baselines and LG-ACO:", len(complete),
          "| of these with ablations:", len(complete & set(by_group.get("abl", {}))))
    print("instances per size:", df.groupby("n").inst.nunique().to_dict(), "| rows", len(df))
    print("methods:", sorted(df.method.unique()))
    return df


if __name__ == "__main__":
    merge(sys.argv[1] if len(sys.argv) > 1 else "")
