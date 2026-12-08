"""Road-network GNN embedding.

A small message-passing network maps every network node (grid cell) to a vector
z_u such that the L1 distance ||z_u - z_v||_1 reconstructs the fastest travel
time between u and v under the development-day mean speeds.

* inputs  : node features computed from the development days only
            (position, free-flow speed, mean speed, three hour-of-day ratios,
            activity) and the 8-neighbour adjacency with edge travel times;
* target  : all-pairs fastest travel time (minutes) from the label-setting search;
* split   : by *node* - pairs touching a validation / test node are never used
            for training, so the reported errors are for nodes whose travel
            times the model has not seen;
* use     : z_u is an input feature of the learned ACO visibility (policy.py).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .network import td_dijkstra

EMB_DIM = 16


def node_features(net, stats):
    lat = (net.lat - net.lat.mean()) / net.lat.std()
    lon = (net.lon - net.lon.mean()) / net.lon.std()
    vff = stats.vff * 3.6 / 30.0
    vst = stats.v_static * 3.6 / 30.0
    prof = stats.profile[:, [8, 12, 18]]
    act = np.log1p(net.weight.astype(float))
    act = (act - act.mean()) / act.std()
    return np.column_stack([lat, lon, vff, vst, prof, act]).astype(np.float32)


def coord_features(net):
    lat = (net.lat - net.lat.mean()) / net.lat.std()
    lon = (net.lon - net.lon.mean()) / net.lon.std()
    return np.column_stack([lat, lon]).astype(np.float32)


def all_pairs_minutes(net, stats):
    """Fastest travel times (minutes) between all nodes under the mean speeds."""
    ve = net.edge_speed(np.tile(stats.v_static[:, None], (1, 2))).tolist()
    T = np.zeros((net.N, net.N))
    for s in range(net.N):
        T[s] = td_dijkstra(net, s, 0.0, ve)[0] / 60.0
    return T


class SageLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.self_lin = nn.Linear(d_in, d_out)
        self.nb_lin = nn.Linear(d_in + 1, d_out)

    def forward(self, h, src, dst, ew, deg):
        msg = torch.cat([h[src], ew[:, None]], dim=1)          # neighbour state + edge travel time
        agg = torch.zeros(h.shape[0], msg.shape[1], device=h.device).index_add_(0, dst, msg) / deg[:, None]
        return self.self_lin(h) + self.nb_lin(agg)


class NetEmbedder(nn.Module):
    def __init__(self, d_in, hidden=64, d_out=EMB_DIM, layers=3):
        super().__init__()
        dims = [d_in] + [hidden] * (layers - 1) + [d_out]
        self.layers = nn.ModuleList([SageLayer(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x, src, dst, ew, deg):
        h = x
        for k, layer in enumerate(self.layers):
            h = layer(h, src, dst, ew, deg)
            if k < len(self.layers) - 1:
                h = torch.relu(h)
        return h

    def pair_minutes(self, z, u, v):
        return torch.exp(self.log_scale) * (z[u] - z[v]).abs().sum(1)


def train_embedding(net, stats, epochs=400, lr=5e-3, seed=C.SEED, verbose=False):
    """Returns (z (N, EMB_DIM) numpy, log dict with loss curves and held-out errors)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = net.N
    T = all_pairs_minutes(net, stats)
    perm = rng.permutation(N)
    n_te, n_va = int(0.15 * N), int(0.15 * N)
    role = np.zeros(N, dtype=int)                     # 0 train, 1 val, 2 test
    role[perm[:n_va]] = 1
    role[perm[n_va:n_va + n_te]] = 2
    iu, iv = np.triu_indices(N, 1)
    pr = np.maximum(role[iu], role[iv])               # a pair inherits the "most held-out" role
    sets = {k: (torch.tensor(iu[pr == r]), torch.tensor(iv[pr == r]), torch.tensor(T[iu[pr == r], iv[pr == r]], dtype=torch.float32))
            for k, r in (("train", 0), ("val", 1), ("test", 2))}
    x = torch.tensor(node_features(net, stats))
    src = torch.tensor(net.e_src, dtype=torch.long)
    dst = torch.tensor(net.e_dst, dtype=torch.long)
    ew_np = net.e_len / net.edge_speed(stats.v_static[:, None])[:, 0] / 60.0
    ew = torch.tensor(ew_np / ew_np.mean(), dtype=torch.float32)
    deg = torch.zeros(N).index_add_(0, dst, torch.ones(len(dst))).clamp(min=1.0)
    model = NetEmbedder(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def loss_of(name, z):
        u, v, t = sets[name]
        pred = model.pair_minutes(z, u, v)
        return nn.functional.smooth_l1_loss(pred, t), (pred - t).abs().mean(), ((pred - t).abs() / t).mean()

    log = dict(train_loss=[], val_loss=[], train_mae=[], val_mae=[])
    best, best_state, best_epoch = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(x, src, dst, ew, deg)
        loss, mae, _ = loss_of("train", z)
        loss.backward()
        opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            z = model(x, src, dst, ew, deg)
            vl, vm, _ = loss_of("val", z)
        log["train_loss"].append(float(loss.detach())); log["train_mae"].append(float(mae.detach()))
        log["val_loss"].append(float(vl)); log["val_mae"].append(float(vm))
        if float(vl) < best:
            best, best_epoch = float(vl), ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and ep % 50 == 0:
            print(ep, round(float(loss), 4), round(float(vl), 4))
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        z = model(x, src, dst, ew, deg)
        res = {}
        u_, v_, t_ = sets["test"]
        log["test_true"] = t_.numpy()
        log["test_pred"] = model.pair_minutes(z, u_, v_).numpy()
        for name in ("train", "val", "test"):
            _, mae, mape = loss_of(name, z)
            res[name + "_mae_min"] = float(mae)
            res[name + "_mape"] = float(mape)
            res[name + "_pairs"] = int(len(sets[name][0]))
    # reference: travel time regressed on great-circle distance (fit on training pairs)
    from .data import haversine_m
    gc = haversine_m(net.lat[iu], net.lon[iu], net.lat[iv], net.lon[iv]) / 1000.0
    tr = pr == 0
    A = np.column_stack([gc[tr], np.ones(tr.sum())])
    coef, *_ = np.linalg.lstsq(A, T[iu[tr], iv[tr]], rcond=None)
    for name, r in (("train", 0), ("val", 1), ("test", 2)):
        m = pr == r
        pred = coef[0] * gc[m] + coef[1]
        tt = T[iu[m], iv[m]]
        if name == "test":
            log["test_pred_gc"] = pred
        res[name + "_mae_min_gc"] = float(np.abs(pred - tt).mean())
        res[name + "_mape_gc"] = float((np.abs(pred - tt) / tt).mean())
    res.update(best_epoch=best_epoch, epochs=epochs, n_nodes=N, n_val_nodes=n_va, n_test_nodes=n_te,
               mean_minutes=float(T[iu, iv].mean()))
    log["summary"] = res
    log["role"] = role
    zn = z.numpy()
    zn = (zn - zn.mean(0)) / (zn.std(0) + 1e-9)
    return zn.astype(np.float32), log
