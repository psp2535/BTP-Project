"""Pre-compute, for every dispatch scenario, the speed fields seen by the
planners (static mean, historical profile, persistence, TCFMu forecast) and the
realised field, and train the road-network GNN embedding on the development days.

Test day d   : statistics and TCFMu fitted on the days before d (rolling origin).
Dev day d    : fitted on the other two development days (cross-fitting), so
               that the learned visibility is trained with out-of-sample forecasts.

Outputs: cache/windows.npz, cache/embedding.npz, results/embedding_log.json,
results/window_errors.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.embed import coord_features, train_embedding  # noqa: E402
from lgaco.forecast import (TCFMu, TrafficStats, persistence_window, profile_window,  # noqa: E402
                            realized_window, static_window)
from lgaco.network import load_network  # noqa: E402


def main():
    net = load_network()
    params = json.load(open(os.path.join(C.RESULTS_DIR, "tcfmu_params.json")))["selected"]
    out, rows = {}, []
    scen = [(d, p, "dev") for d, p in C.DEV_SCENARIOS] + [(d, p, "test") for d, p in C.TEST_SCENARIOS]
    models = {}
    for day, period, kind in scen:
        train_days = list(range(day)) if kind == "test" else [d for d in C.DEV_DAYS if d != day]
        key = tuple(train_days)
        if key not in models:
            st = TrafficStats(net, train_days)
            models[key] = (st, TCFMu(st, params).fit())
            print("fitted", kind, "day", day, "train days", train_days, "samples", models[key][1].n_train, flush=True)
        st, tc = models[key]
        a = day * 24 + C.DISPATCH_ISSUE_HOURS[period]
        w = dict(static=static_window(st), profile=profile_window(st, a), persistence=persistence_window(st, a),
                 tcfmu=tc.forecast_window(a), oracle=realized_window(net, a))
        for k, v in w.items():
            out[f"{k}_{day}_{period}"] = v
            if k != "oracle":
                rows.append(dict(kind=kind, day=C.DAYS[day], period=period, info=k,
                                 mae_kmh=float(np.abs(v - w["oracle"]).mean() * 3.6),
                                 bias_kmh=float((v - w["oracle"]).mean() * 3.6)))
        out[f"vff_{day}_{period}"] = st.vff
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(C.CACHE_DIR, "windows.npz"), **out)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "window_errors.csv"), index=False)
    print(df.groupby(["kind", "info"])[["mae_kmh", "bias_kmh"]].mean().round(3).to_string())

    # ---- GNN embedding (development days only)
    st = TrafficStats(net, C.DEV_DAYS)
    z, log = train_embedding(net, st, verbose=True)
    np.savez_compressed(os.path.join(C.CACHE_DIR, "embedding.npz"), z=z, coords=coord_features(net), role=log["role"],
                        test_true=log["test_true"], test_pred=log["test_pred"], test_pred_gc=log["test_pred_gc"])
    json.dump(dict(summary=log["summary"], train_loss=log["train_loss"], val_loss=log["val_loss"],
                   train_mae=log["train_mae"], val_mae=log["val_mae"]),
              open(os.path.join(C.RESULTS_DIR, "embedding_log.json"), "w"), indent=1)
    print(json.dumps(log["summary"], indent=1))


if __name__ == "__main__":
    main()
