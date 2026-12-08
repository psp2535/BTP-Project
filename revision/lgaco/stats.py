"""Paired statistics over instances."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def paired(a, b, n_boot=10000, seed=0):
    """Compare paired samples a (candidate) and b (reference), lower is better.

    Returns the mean relative difference 100 (a - b) / b in percent, its 95 %
    percentile-bootstrap interval (instances resampled with replacement), the
    two-sided Wilcoxon signed-rank p-value, and win / tie / loss counts of a."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)      # a method may not have been run on every instance
    a, b = a[ok], b[ok]
    d = 100.0 * (a - b) / b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nz = np.abs(a - b) > 1e-9
    p = float(wilcoxon(a[nz], b[nz]).pvalue) if nz.sum() >= 6 else float("nan")
    return dict(n=int(len(d)), mean=float(d.mean()), lo=float(lo), hi=float(hi), median=float(np.median(d)), p=p,
                win=int((a < b - 1e-9).sum()), tie=int((~nz).sum()), loss=int((a > b + 1e-9).sum()))


def fmt_p(p):
    if np.isnan(p):
        return "n/a"
    return "<0.001" if p < 1e-3 else f"{p:.3f}"
