"""TCFMu - traffic congestion forecasting model (XGBoost) and its baselines.

Protocol
--------
* The unit of observation is (cell i, absolute hour a).  The congestion ratio is
  r[i, a] = v[i, a] / v_ff[i]; classes are FreeFlow (r >= 0.80), Moderate
  (0.60 <= r < 0.80) and Congested (r < 0.60); see config.CONG_THRESHOLDS.
* A forecast is issued when hour `a` has just been completed and targets hour
  a + k for a horizon k = 1..MAX_HORIZON.  Every feature is computable from
  information available at the end of hour `a` plus statistics of the training
  days: no feature uses the target hour.
* All training-derived statistics (v_ff, class-conditional mean ratios, hourly
  profiles) are computed from the training days of the fold only.
* Class probabilities are converted into a speed forecast by
      v_hat[i, a+k] = v_ff[i] * sum_c p_c * rbar[i, c]
  with rbar[i, c] the mean ratio of class c in cell i on the training days.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from . import config as C

FEATURES = ["lag0", "lag1", "lag2", "nb_lag0", "net_lag0", "net_lag1", "dev0", "net_dev0",
            "log_count0", "prof_target", "prof_issue", "prof_mode_target", "vff", "row", "col",
            "hod_sin", "hod_cos", "horizon"]
XGB_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", n_jobs=4, random_state=C.SEED)


def _nanmean(x, axis):
    cnt = np.sum(~np.isnan(x), axis=axis)
    s = np.nansum(x, axis=axis)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def classify(ratio):
    """0 = FreeFlow, 1 = Moderate, 2 = Congested; -1 where the ratio is NaN."""
    lo, hi = C.CONG_THRESHOLDS
    out = np.where(ratio >= hi, 0, np.where(ratio >= lo, 1, 2))
    return np.where(np.isnan(ratio), -1, out)


class TrafficStats:
    """Training-day statistics of a fold."""

    def __init__(self, net, train_days):
        self.net = net
        self.train_days = list(train_days)
        ah = np.arange(C.N_DAYS * C.N_HOURS)
        self.train_hours = np.isin(ah // 24, self.train_days)
        v = net.obs_speed                                   # (N, 168) m/s
        vt = np.where(self.train_hours[None, :], v, np.nan)
        glob = np.nanpercentile(vt, C.FF_PERCENTILE)
        self.vff = np.array([np.nanpercentile(row, C.FF_PERCENTILE) if np.sum(~np.isnan(row)) >= 10
                             else glob for row in vt])
        self.ratio = v / self.vff[:, None]                  # all hours; only past hours are used as features
        self.cls = classify(self.ratio)
        rt = np.where(self.train_hours[None, :], self.ratio, np.nan)
        ct = np.where(self.train_hours[None, :], self.cls, -1)
        # class-conditional mean ratios (cell-specific with global fallback)
        g = np.array([np.nanmean(rt[ct == c]) if np.any(ct == c) else np.nan for c in range(3)])
        g = np.where(np.isnan(g), np.array([0.9, 0.65, 0.4]), g)
        self.rbar = np.tile(g, (net.N, 1))
        for c in range(3):
            m = ct == c
            cnt = m.sum(1)
            s = np.where(m, rt, 0.0).sum(1)
            use = cnt >= 3
            self.rbar[use, c] = s[use] / cnt[use]
        # hour-of-day profile of the ratio and modal class
        hod = ah % 24
        prof = np.full((net.N, 24), np.nan)
        mode = np.zeros((net.N, 24), dtype=np.int64)
        for h in range(24):
            sel = self.train_hours & (hod == h)
            if sel.any():
                prof[:, h] = _nanmean(rt[:, sel], 1)
                cnts = np.stack([(ct[:, sel] == c).sum(1) for c in range(3)], 1)
                mode[:, h] = cnts.argmax(1)
        cell_mean = _nanmean(rt, 1)
        hour_mean = _nanmean(prof, 0)
        hour_mean = np.where(np.isnan(hour_mean), np.nanmean(rt), hour_mean)
        prof = np.where(np.isnan(prof), np.where(np.isnan(cell_mean)[:, None], hour_mean[None, :],
                                                 cell_mean[:, None]), prof)
        self.profile = prof                                  # (N, 24) mean ratio
        self.profile_mode = mode
        # time-independent speed: count-weighted mean of the daytime training hours
        day = self.train_hours & np.isin(hod, C.DAYTIME_HOURS)
        w = np.where(np.isnan(v[:, day]), 0.0, net.obs_count[:, day])
        self.v_static = np.nansum(np.where(np.isnan(v[:, day]), 0.0, v[:, day]) * w, 1) / np.maximum(w.sum(1), 1e-9)
        self.v_static = np.where(w.sum(1) > 0, self.v_static, np.nanmean(self.v_static))
        # neighbour lists for the spatial lag
        self.nbrs = [[] for _ in range(net.N)]
        for s, d in zip(net.e_src, net.e_dst):
            self.nbrs[s].append(d)
        self.nb_mat = np.zeros((net.N, net.N))
        for i, nb in enumerate(self.nbrs):
            self.nb_mat[i, nb] = 1.0

    # ------------------------------------------------------------------ features
    def features(self, a, k):
        """Feature matrix (N, F) for a forecast issued after hour `a` with horizon k."""
        net, r = self.net, self.ratio
        lag = lambda j: r[:, a - j] if a - j >= 0 else np.full(net.N, np.nan)  # noqa: E731
        l0, l1, l2 = lag(0), lag(1), lag(2)
        ok = ~np.isnan(l0)
        nb_cnt = self.nb_mat @ ok.astype(float)
        nb = np.where(nb_cnt > 0, (self.nb_mat @ np.where(ok, l0, 0.0)) / np.maximum(nb_cnt, 1), np.nan)
        net0 = np.nanmean(l0) if ok.any() else np.nan
        net1 = np.nanmean(l1) if np.any(~np.isnan(l1)) else np.nan
        hod_a, hod_t = a % 24, (a + k) % 24
        dev0 = l0 - self.profile[:, hod_a]
        net_dev0 = np.nanmean(dev0) if ok.any() else np.nan
        n = net.N
        cols = [l0, l1, l2, nb, np.full(n, net0), np.full(n, net1), dev0, np.full(n, net_dev0),
                np.log1p(net.obs_count[:, a]), self.profile[:, hod_t], self.profile[:, hod_a],
                self.profile_mode[:, hod_t].astype(float), self.vff * 3.6 / 60.0,
                net.rc[:, 0] / C.N_ROWS, net.rc[:, 1] / C.N_COLS,
                np.full(n, np.sin(2 * np.pi * hod_t / 24.0)), np.full(n, np.cos(2 * np.pi * hod_t / 24.0)),
                np.full(n, float(k))]
        return np.stack(cols, 1)

    def dataset(self, days, horizons=range(1, C.MAX_HORIZON + 1)):
        """Stack samples whose issue hour and target hour both fall on `days`."""
        ah = np.arange(C.N_DAYS * C.N_HOURS)
        in_days = np.isin(ah // 24, list(days))
        X, y, r, meta = [], [], [], []
        for a in ah:
            if not in_days[a] or a < C.FIRST_VALID_ABS_HOUR or a > C.LAST_VALID_ABS_HOUR:
                continue
            for k in horizons:
                t = a + k
                if t > C.LAST_VALID_ABS_HOUR or not in_days[t]:
                    continue
                tgt = self.cls[:, t]
                ok = tgt >= 0
                if not ok.any():
                    continue
                X.append(self.features(a, k)[ok])
                y.append(tgt[ok])
                r.append(self.ratio[ok, t])
                idx = np.nonzero(ok)[0]
                meta.append(np.stack([idx, np.full(len(idx), a), np.full(len(idx), k)], 1))
        return np.concatenate(X), np.concatenate(y), np.concatenate(r), np.concatenate(meta)


class TCFMu:
    """XGBoost congestion-state classifier with a probability-to-speed read-out."""

    def __init__(self, stats, params=None):
        self.stats = stats
        self.params = dict(XGB_PARAMS)
        if params:
            self.params.update(params)
        self.model = None

    def fit(self, X=None, y=None):
        if X is None:
            X, y, _, _ = self.stats.dataset(self.stats.train_days)
        self.model = xgb.XGBClassifier(objective="multi:softprob", num_class=3, **self.params)
        self.model.fit(X, y)
        self.n_train = len(y)
        return self

    def proba(self, X):
        p = self.model.predict_proba(X)
        if p.shape[1] < 3:  # a class absent from the training fold
            full = np.zeros((len(p), 3))
            full[:, self.model.classes_] = p
            p = full
        return p

    def speed_from_proba(self, p, nodes):
        return self.stats.vff[nodes] * np.sum(p * self.stats.rbar[nodes], axis=1)

    def forecast_window(self, a, n_hours=C.MAX_HORIZON):
        """Speed forecast (N, n_hours) in m/s for hours a+1 .. a+n_hours, issued after hour a."""
        nodes = np.arange(self.stats.net.N)
        out = np.zeros((len(nodes), n_hours))
        for k in range(1, n_hours + 1):
            kk = min(k, C.MAX_HORIZON)
            out[:, k - 1] = self.speed_from_proba(self.proba(self.stats.features(a, kk)), nodes)
        return out


# -------------------------------------------------------------------------- speed fields
def static_window(stats, n_hours=C.MAX_HORIZON):
    return np.tile(stats.v_static[:, None], (1, n_hours))


def profile_window(stats, a, n_hours=C.MAX_HORIZON):
    """Historical hour-of-day profile for hours a+1 .. a+n_hours."""
    hod = (a + 1 + np.arange(n_hours)) % 24
    return stats.vff[:, None] * stats.profile[:, hod]


def persistence_window(stats, a, n_hours=C.MAX_HORIZON):
    r = stats.ratio[:, a]
    r = np.where(np.isnan(r), stats.profile[:, a % 24], r)
    return np.tile((stats.vff * r)[:, None], (1, n_hours))


def realized_window(net, a, n_hours=C.MAX_HORIZON):
    """Observed (gap-filled) speeds for hours a+1 .. a+n_hours; the last valid hour persists."""
    f = net.filled_speed()
    idx = np.minimum(a + 1 + np.arange(n_hours), C.LAST_VALID_ABS_HOUR)
    return f[:, idx]
