"""TCFMu experiment: hyper-parameter selection on the development days and
rolling-origin evaluation on the four test days against five baselines.

Outputs (results/):
  tcfmu_params.json     selected hyper-parameters and the development grid
  forecast_folds.csv    accuracy / macro-F1 / speed errors per test day and model
  forecast_horizon.csv  the same per forecast horizon
  forecast_confusion.json, forecast_importance.csv, forecast_summary.json
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lgaco import config as C  # noqa: E402
from lgaco.forecast import FEATURES, TCFMu, TrafficStats, XGB_PARAMS, classify  # noqa: E402
from lgaco.network import load_network  # noqa: E402


def impute(X, med):
    return np.where(np.isnan(X), med[None, :], X)


def scores(y, pred, v_true, v_pred):
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
                rec_free=np.mean(pred[y == 0] == 0), rec_mod=np.mean(pred[y == 1] == 1),
                rec_cong=np.mean(pred[y == 2] == 2) if np.any(y == 2) else np.nan,
                mae_kmh=np.abs(v_pred - v_true).mean() * 3.6,
                rmse_kmh=np.sqrt(((v_pred - v_true) ** 2).mean()) * 3.6,
                mape=np.mean(np.abs(v_pred - v_true) / v_true))


def main():
    net = load_network()
    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    # ------------------------------------------------ hyper-parameters (development days only)
    st = TrafficStats(net, [0, 1])
    Xtr, ytr, _, _ = st.dataset([0, 1])
    Xva, yva, _, _ = st.dataset([2])
    grid = []
    for md, ne, lr in itertools.product([3, 4, 6], [100, 300], [0.03, 0.1]):
        m = TCFMu(st, dict(max_depth=md, n_estimators=ne, learning_rate=lr)).fit(Xtr, ytr)
        p = m.proba(Xva).argmax(1)
        grid.append(dict(max_depth=md, n_estimators=ne, learning_rate=lr, val_acc=float(accuracy_score(yva, p)),
                         val_f1=float(f1_score(yva, p, average="macro"))))
        print(grid[-1], flush=True)
    best = max(grid, key=lambda g: g["val_f1"])
    params = dict(max_depth=best["max_depth"], n_estimators=best["n_estimators"], learning_rate=best["learning_rate"])
    json.dump(dict(selected=params, grid=grid, base=XGB_PARAMS, n_train=int(len(ytr)), n_val=int(len(yva)),
                   protocol="train Feb 2-3, validate Feb 4"),
              open(os.path.join(C.RESULTS_DIR, "tcfmu_params.json"), "w"), indent=1)
    print("selected", params)

    # ------------------------------------------------ rolling-origin evaluation
    rows, hrows, conf, imp, counts = [], [], {}, [], []
    for day in C.TEST_DAYS:
        train_days = list(range(day))
        st = TrafficStats(net, train_days)
        Xtr, ytr, rtr, _ = st.dataset(train_days)
        Xte, yte, rte, mte = st.dataset([day])
        node, a, k = mte[:, 0], mte[:, 1], mte[:, 2]
        v_true = rte * st.vff[node]
        med = np.nanmedian(Xtr, axis=0)
        t0 = time.time()
        tc = TCFMu(st, params).fit(Xtr, ytr)
        fit_s = time.time() - t0
        P = {}
        V = {}
        p = tc.proba(Xte)
        P["TCFMu (XGBoost)"], V["TCFMu (XGBoost)"] = p.argmax(1), tc.speed_from_proba(p, node)
        # direct regression on the speed ratio with the same features
        reg = xgb.XGBRegressor(**{**XGB_PARAMS, **params}).fit(Xtr, rtr)
        r_hat = reg.predict(Xte)
        P["XGBoost regression"], V["XGBoost regression"] = classify(r_hat), r_hat * st.vff[node]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(impute(Xtr, med), ytr)
        p = lr.predict_proba(impute(Xte, med))
        full = np.zeros((len(p), 3)); full[:, lr.classes_] = p
        P["Logistic regression"], V["Logistic regression"] = full.argmax(1), st.vff[node] * (full * st.rbar[node]).sum(1)
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=4, random_state=C.SEED).fit(impute(Xtr, med), ytr)
        p = rf.predict_proba(impute(Xte, med))
        full = np.zeros((len(p), 3)); full[:, rf.classes_] = p
        P["Random forest"], V["Random forest"] = full.argmax(1), st.vff[node] * (full * st.rbar[node]).sum(1)
        prof_r = st.profile[node, (a + k) % 24]
        P["Historical profile"], V["Historical profile"] = classify(prof_r), prof_r * st.vff[node]
        pers_r = np.where(np.isnan(Xte[:, 0]), st.profile[node, a % 24], Xte[:, 0])
        P["Persistence"], V["Persistence"] = classify(pers_r), pers_r * st.vff[node]
        stat_r = st.v_static[node] / st.vff[node]
        P["Static mean"], V["Static mean"] = classify(stat_r), st.v_static[node]
        for name in P:
            rows.append(dict(day=C.DAYS[day], model=name, n_train=len(ytr), n_test=len(yte), **scores(yte, P[name], v_true, V[name])))
            for kk in range(1, C.MAX_HORIZON + 1):
                s = k == kk
                hrows.append(dict(day=C.DAYS[day], model=name, horizon=kk, n=int(s.sum()), **scores(yte[s], P[name][s], v_true[s], V[name][s])))
            conf.setdefault(name, np.zeros((3, 3), dtype=int))
            conf[name] += confusion_matrix(yte, P[name], labels=[0, 1, 2])
        g = tc.model.get_booster().get_score(importance_type="gain")
        tot = sum(g.values())
        imp.append({"day": C.DAYS[day], **{FEATURES[int(f[1:])]: v / tot for f, v in g.items()}})
        counts.append(dict(day=C.DAYS[day], train_days=[C.DAYS[d] for d in train_days], n_train=int(len(ytr)), n_test=int(len(yte)),
                           train_share=np.round(np.bincount(ytr, minlength=3) / len(ytr), 4).tolist(),
                           test_share=np.round(np.bincount(yte, minlength=3) / len(yte), 4).tolist(), fit_seconds=round(fit_s, 2)))
        print(pd.DataFrame([r for r in rows if r["day"] == C.DAYS[day]])[["model", "acc", "f1", "rec_cong", "mae_kmh", "rmse_kmh"]].round(4).to_string(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "forecast_folds.csv"), index=False)
    pd.DataFrame(hrows).to_csv(os.path.join(C.RESULTS_DIR, "forecast_horizon.csv"), index=False)
    pd.DataFrame(imp).fillna(0.0).to_csv(os.path.join(C.RESULTS_DIR, "forecast_importance.csv"), index=False)
    json.dump({k: v.tolist() for k, v in conf.items()}, open(os.path.join(C.RESULTS_DIR, "forecast_confusion.json"), "w"), indent=1)
    w = df.assign(w=df.n_test)
    pooled = w.groupby("model").apply(lambda g: pd.Series({c: np.average(g[c], weights=g.w) for c in ["acc", "f1", "mae_kmh", "rmse_kmh", "mape"]}))
    json.dump(dict(folds=counts, pooled=pooled.round(5).to_dict("index"), features=FEATURES),
              open(os.path.join(C.RESULTS_DIR, "forecast_summary.json"), "w"), indent=1)
    print(pooled.round(4).to_string())


if __name__ == "__main__":
    main()
