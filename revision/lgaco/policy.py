"""Learned visibility for the fleet-level ACO (the "LG" in LG-ACO).

The network outputs *log-corrections* of the hand-crafted time-dependent
visibility used by TD-ACO:

    log eta_LG(i -> j | b, class)  = log eta_TD(i -> j | b, class) + f_cc[i, j]
    log eta_LG(new route g at j)   = log eta_TD(...) + f_end[i] + f_start[g, j]

The last layer of every head is initialised to zero, so an untrained network
reproduces TD-ACO exactly.  Training follows DeepACO (Ye et al., 2023):
REINFORCE on plans sampled from the visibility alone (uniform trails), with the
mean cost of the sampled ants as the baseline.

Node inputs are either the road-network GNN embedding of the customer's node
(`node_feats = z`), the node coordinates, or nothing (ablations).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .emissions import CAP

RES_SCALE = 3.0     # corrections are bounded to [-3, 3] through tanh
K_NEAR = 5


def instance_features(pl, node_feats):
    """Build the input tensors of one instance from the planner's own cost model.

    pl         : Planner (hand-crafted visibility, forecast-based tensors)
    node_feats : (N, d) per network node, or None"""
    inst = pl.inst
    n, D, G = pl.n, pl.D, pl.G
    c0 = pl.leg[0, 0, D:, D:] / pl.scale                         # (n, n) leg cost at dispatch, class 0
    cm = pl.leg[0, pl.B // 2, D:, D:] / pl.scale
    cl = pl.leg[0, pl.B - 1, D:, D:] / pl.scale
    off = ~np.eye(n, dtype=bool)
    c0s = np.where(off, c0, np.inf)
    near = np.sort(c0s, axis=1)[:, :K_NEAR].mean(1)              # mean cost to the K nearest customers
    out = np.stack([pl.leg[pl.g_cls[g], 0, pl.g_dep[g], D:] for g in range(G)]) / pl.scale   # (G, n)
    back = np.stack([pl.leg[pl.g_cls[g], 0, D:, pl.g_dep[g]] for g in range(G)]) / pl.scale  # (G, n)
    out_min, back_min = out.min(0), back.min(0)
    dem = pl.demand / CAP[0]
    fleet_cap = float((CAP[pl.g_cls] * pl.g_cnt).sum())
    ctx = np.array([n / 100.0, D / 4.0, pl.demand.sum() / fleet_cap, pl.demand.sum() / (n * CAP[0])])
    node = [dem, np.log(out_min), np.log(back_min), np.log(near), np.log(np.where(off, c0, 0).sum(1) / (n - 1))]
    node = np.column_stack(node + [np.tile(ctx, (n, 1))])
    if node_feats is not None:
        node = np.column_stack([node, node_feats[inst.cust]])
    eps = 1e-6
    rank = np.argsort(np.argsort(c0s, axis=1), axis=1) / max(n - 1, 1)
    sav = back_min[:, None] + out_min[None, :] - c0
    pair = np.stack([np.log(c0 + eps), np.log((cm + eps) / (c0 + eps)), np.log((cl + eps) / (c0 + eps)),
                     np.log((c0 + eps) / near[:, None]), np.log((c0 + eps) / near[None, :]), sav, rank,
                     dem[:, None] + dem[None, :]], axis=-1)
    pair[~off] = 0.0
    cls1h = np.eye(len(CAP))[pl.g_cls]                           # (G, U)
    start = np.concatenate([
        np.repeat(cls1h[:, None, :], n, axis=1),
        np.log(out)[..., None], np.log(out / out_min[None, :])[..., None],
        np.log(back / back_min[None, :])[..., None],
        (pl.demand[None, :] / CAP[pl.g_cls][:, None])[..., None],
        np.tile((pl.g_cnt / pl.g_cnt.sum())[:, None, None], (1, n, 1)),
    ], axis=-1)                                                  # (G, n, U + 5)
    f32 = lambda a: torch.tensor(a, dtype=torch.float32)         # noqa: E731
    return dict(node=f32(node), pair=f32(pair), start=f32(start))


def _mlp(d_in, hidden, d_out, zero_last=False):
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_out))
    if zero_last:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


class VisibilityNet(nn.Module):
    def __init__(self, d_node, d_pair=8, d_start=len(CAP) + 5, hidden=64, d_h=32):
        super().__init__()
        self.enc = _mlp(d_node, hidden, d_h)
        self.pair = _mlp(2 * d_h + d_pair, hidden, 1, zero_last=True)
        self.start = _mlp(d_h + d_start, hidden, 1, zero_last=True)
        self.end = _mlp(d_h, hidden, 1, zero_last=True)

    def forward(self, f):
        h = self.enc(f["node"])                                  # (n, d_h)
        n = h.shape[0]
        hi = h[:, None, :].expand(n, n, -1)
        hj = h[None, :, :].expand(n, n, -1)
        fcc = RES_SCALE * torch.tanh(self.pair(torch.cat([hi, hj, f["pair"]], -1)).squeeze(-1))
        G = f["start"].shape[0]
        fst = RES_SCALE * torch.tanh(self.start(torch.cat([h[None].expand(G, n, -1), f["start"]], -1)).squeeze(-1))
        fen = RES_SCALE * torch.tanh(self.end(h).squeeze(-1))
        return fcc, fst, fen


def to_numpy(resid):
    return tuple(r.detach().numpy().astype(np.float64) for r in resid)


def reinforce_loss(pl, resid, rng, n_ants=20, PH=None, alpha=1.0):
    """Sample `n_ants` plans from the current visibility and return the
    REINFORCE surrogate loss together with the sampled costs.

    PH = None uses uniform trails (DeepACO training); passing warmed-up trails
    gives the pheromone-aware variant, in which the trails enter as constants."""
    pl.set_residual(to_numpy(resid))
    trails = pl.new_trails() if PH is None else [t.copy() for t in PH]
    res = pl.construct(trails, rng, n_ants, alpha=alpha, q0=0.0, xi=0.0, record=True)
    fcc, fst, fen = resid
    n, G = pl.n, pl.G
    cur = torch.tensor(res["rec_cur"])                           # (n, A)
    has = torch.tensor(res["rec_has"])
    base = torch.tensor(res["rec_base"])                         # (n, A, O)
    r_c = fcc[cur]                                               # (n, A, n)
    r_n = (fen[cur] * has)[..., None] + fst.reshape(1, 1, G * n)
    logits = torch.log(base.clamp(min=1e-30)) + pl.beta * torch.cat([r_c, r_n], -1)
    logits = logits.masked_fill(base <= 0, -1e9)
    logp = torch.log_softmax(logits, -1).gather(-1, torch.tensor(res["rec_ch"])[..., None]).squeeze(-1)
    logp = (logp * torch.tensor(res["rec_act"])).sum(0)          # (A,)
    cost = torch.tensor(res["cost"], dtype=torch.float32)
    adv = (cost - cost.mean()) / (cost.std() + 1e-6)
    return (adv * logp).mean(), res["cost"]


def load_policy(path):
    ck = torch.load(path, weights_only=False)
    net = VisibilityNet(ck["d_node"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


def residual_for(net, pl, node_feats):
    with torch.no_grad():
        return to_numpy(net(instance_features(pl, node_feats)))
