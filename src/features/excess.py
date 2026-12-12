"""Round 26: excess-energy shape features (fixed per-window transform, no library, no matching).

Floor B_b = 20th percentile of each band's linear energy over the window's observed minutes.
Excess E[m, b] = max(M - B, 0). Features describe the spectral shape and time course of the
excess: what kind of sound was added, not which recording it came from.
"""
from __future__ import annotations

import numpy as np

from src import config as C

LOGF = np.log10(C.BAND_CENTRES_HZ / 1000.0)
NB = C.N_BANDS


def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(x)


def one(W):
    obs = np.isfinite(W).all(1)
    f = []
    M = 10 ** (W[obs] / 10)
    if len(M) < 3:
        return [np.nan] * N_FEAT
    B = np.quantile(M, 0.2, axis=0)
    E = np.maximum(M - B, 0.0)
    tot = M.sum()
    Ebm = E.sum(0)                                        # excess per band
    sh_all = _db(Ebm + 1e-30) - _db(Ebm.mean() + 1e-30)   # normalised excess spectrum
    em = E.sum(1)
    k = int(np.argmax(em))
    Ek = E[k]
    sh_pk = _db(Ek + 1e-30) - _db(Ek.mean() + 1e-30)
    snr_b = _db(Ek + B) - _db(B)                          # peak-minute excess over floor per band (dB)
    w = Ebm / max(Ebm.sum(), 1e-30)
    cen = float((w * LOGF).sum())
    slope = float(np.polyfit(LOGF, np.clip(sh_all, -30, 30), 1)[0])
    frac = em / max(em.sum(), 1e-30)
    act = _db(M.sum(1)) - _db(B.sum()) > 3.0
    # longest run of active minutes, count of runs
    runs, cur, best = 0, 0, 0
    for a in act:
        cur = cur + 1 if a else 0
        best = max(best, cur)
        runs += int(a and cur == 1)
    reg = [Ebm[s].sum() / max(Ebm.sum(), 1e-30) for s in (slice(0, 9), slice(9, 17), slice(17, 25))]
    f += list(np.clip(sh_all, -30, 30)) + list(np.clip(sh_pk, -30, 30)) + list(np.clip(snr_b, 0, 40))
    f += [cen, slope, Ebm.sum() / tot, Ek.sum() / M[k].sum(), float(act.sum()), float(best), float(runs),
          float((frac ** 2).sum()), float(snr_b.max()), float((snr_b > 3).sum())] + reg
    return f


NAMES = ([f"xs_shall_{b}" for b in range(NB)] + [f"xs_shpk_{b}" for b in range(NB)] + [f"xs_snr_{b}" for b in range(NB)]
         + ["xs_centroid", "xs_slope", "xs_share_all", "xs_share_pk", "xs_n_active", "xs_longest", "xs_runs",
            "xs_conc", "xs_snr_max", "xs_n_bands3", "xs_low", "xs_mid", "xs_high"])
N_FEAT = len(NAMES)


def compute(X):
    return np.array([one(W) for W in X.astype(float)], float), list(NAMES)
