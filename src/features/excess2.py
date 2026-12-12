"""Round 30: passage-dynamics features of the excess energy (fixed per-window transform, no library).

A vessel passage rises and falls, high bands peak more sharply than low bands, and the spectrum
changes smoothly between minutes; stationary added sound does not. Same floor as excess.py.
"""
from __future__ import annotations

import numpy as np

REG = (slice(0, 9), slice(9, 17), slice(17, 25))
NAMES = ([f"x2_peaky_{r}" for r in "lmh"] + [f"x2_width_{r}" for r in "lmh"] + [f"x2_tpk_{r}" for r in "lmh"]
         + ["x2_tpk_hl", "x2_stab", "x2_stab_min", "x2_flat_pk", "x2_asym", "x2_peakpos", "x2_rise", "x2_fall",
            "x2_twin_corr", "x2_cv_active", "x2_hl_ratio_pk", "x2_hl_ratio_all"])
N_FEAT = len(NAMES)


def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(x)


def one(W):
    obs = np.isfinite(W).all(1)
    M = 10 ** (W[obs] / 10)
    n = len(M)
    if n < 4:
        return [np.nan] * N_FEAT
    B = np.quantile(M, 0.2, axis=0)
    E = np.maximum(M - B, 0.0)
    er = np.stack([E[:, r].sum(1) for r in REG], 1)              # (n, 3) excess per region
    peaky = er.max(0) / np.maximum(er.mean(0), 1e-30)
    width = (er >= 0.5 * er.max(0, keepdims=True)).sum(0).astype(float)
    tpk = er.argmax(0).astype(float)
    em = E.sum(1); k = int(np.argmax(em))
    act = _db(M.sum(1)) - _db(B.sum()) > 3.0
    S = _db(E + 1e-3 * B) - _db(B)                               # per-cell excess over floor (dB)
    idx = np.flatnonzero(act)
    cors = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1:
            u, v = S[a] - S[a].mean(), S[b] - S[b].mean()
            cors.append(float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-12)))
    stab = np.mean(cors) if cors else np.nan
    stab_min = np.min(cors) if cors else np.nan
    pk = E[k] + 1e-30
    flat = float(np.exp(np.mean(np.log(pk))) / pk.mean())
    left, right = em[:k + 1], em[k:]
    rise = float(_db(em[k] + 1e-30) - _db(left.min() + 1e-30)) if k > 0 else 0.0
    fall = float(_db(em[k] + 1e-30) - _db(right.min() + 1e-30)) if k < n - 1 else 0.0
    asym = rise - fall
    # two strongest separated peaks: spectral similarity (a second excerpt of the same kind?)
    em2 = em.copy(); em2[max(k - 2, 0):k + 3] = 0
    j = int(np.argmax(em2))
    u, v = S[k] - S[k].mean(), S[j] - S[j].mean()
    twin = float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-12)) if em2[j] > 0 else 0.0
    cv_act = float(em[act].std() / max(em[act].mean(), 1e-30)) if act.sum() > 1 else 0.0
    hl_pk = float(_db(E[k, 17:].sum() + 1e-30) - _db(E[k, :9].sum() + 1e-30))
    hl_all = float(_db(E[:, 17:].sum() + 1e-30) - _db(E[:, :9].sum() + 1e-30))
    return (list(np.clip(peaky, 0, n)) + list(width) + list(tpk)
            + [tpk[2] - tpk[0], stab, stab_min, flat, asym, k / max(n - 1, 1), rise, fall, twin, cv_act,
               np.clip(hl_pk, -60, 60), np.clip(hl_all, -60, 60)])


def compute(X):
    return np.array([one(W) for W in X.astype(float)], float), list(NAMES)
