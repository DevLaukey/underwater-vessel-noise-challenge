"""Metrics. Primary: RMSE on share_added_vessel, leaderboard score = 1 - RMSE."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def regression_report(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return {"rmse": rmse, "score": 1 - rmse, "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)), "n": int(len(y))}


def auc(present, score):
    present = np.asarray(present, bool)
    if present.all() or (~present).all():
        return float("nan")
    return float(roc_auc_score(present, score))


def stratified_rmse(y, p, edges=(0, 1e-9, 0.05, 0.2, 0.5, 0.8, 1.0001)):
    y, p = np.asarray(y), np.asarray(p)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y >= lo) & (y < hi)
        if m.any():
            out[f"[{lo:.2g},{hi:.2g})"] = (int(m.sum()), float(np.sqrt(np.mean((p[m] - y[m]) ** 2))),
                                         float(np.mean(p[m] - y[m])))
    return out


def bootstrap_rmse_ci(y, p, groups=None, n_boot=1000, seed=0):
    """95% CI of RMSE; cluster bootstrap over `groups` when given."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    se = (p - y) ** 2
    if groups is None:
        idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
        vals = [np.sqrt(se[i].mean()) for i in idx]
    else:
        g = np.asarray(groups)
        ug, inv = np.unique(g, return_inverse=True)
        sums = np.bincount(inv, se); cnts = np.bincount(inv)
        vals = []
        for _ in range(n_boot):
            s = rng.integers(0, len(ug), len(ug))
            vals.append(np.sqrt(sums[s].sum() / cnts[s].sum()))
    return tuple(np.percentile(vals, [2.5, 97.5]).tolist())
