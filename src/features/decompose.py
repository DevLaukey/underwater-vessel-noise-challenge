"""Energy-decomposition features (round 12).

The target is counted vessel energy / mixture energy over observed cells. These
features split each window's energy into physically meaningful parts, using
only the window itself and the cached clip-matcher features (round11):
  * excess energy above per-band floors (several floor estimates), overall and
    per frequency region, and its time concentration;
  * energy explained by matched events, split into vessel-like and
    background-recording-like parts with soft weights from the fit margin;
  * excess energy that no matched VTUAD event explains (natural events).
All are fixed per-window transforms; nothing is fitted.
"""
from __future__ import annotations

import numpy as np

from src import config as C

REGIONS = {"lf": C.BAND_CENTRES_HZ < 200, "mf": (C.BAND_CENTRES_HZ >= 200) & (C.BAND_CENTRES_HZ < 1000),
           "hf": C.BAND_CENTRES_HZ >= 1000}


def _floor(X, how):
    with np.errstate(all="ignore"):
        if how == "min":
            return np.nanmin(X, 1)
        return np.nanpercentile(X, how, axis=1)


def excess_features(X):
    """X (n, 15, 25) dB -> dict of (n,) arrays."""
    obs = np.isfinite(X[:, :, 0])
    E = np.where(np.isfinite(X), 10 ** (np.nan_to_num(X) / 10), 0.0)
    M = E.sum((1, 2))
    nobs = obs.sum(1)
    out = {}
    for how in ("min", 25, 50):
        F = 10 ** (_floor(X, how) / 10)                       # (n, 25)
        Bt = F * nobs[:, None]                                 # background energy if floor everywhere
        out[f"fe_excess_{how}"] = np.clip(1 - Bt.sum(1) / M, 0, 1)
        for r, m in REGIONS.items():
            out[f"fe_excess_{how}_{r}"] = np.clip(1 - Bt[:, m].sum(1) / E[:, :, m].sum((1, 2)), 0, 1)
            out[f"fe_regionfrac_{r}"] = E[:, :, m].sum((1, 2)) / M
    # Time concentration of the excess: share of excess in the top 1/3/5 minutes.
    F50 = 10 ** (_floor(X, 50) / 10)
    ex = np.clip(E - F50[:, None, :], 0, None).sum(2) * obs     # (n, 15)
    tot = ex.sum(1) + 1e-30
    s = -np.sort(-ex, 1)
    for k in (1, 3, 5):
        out[f"fe_excess_top{k}min"] = s[:, :k].sum(1) / tot
    out["fe_excess_minutes_10pct"] = (ex > 0.1 * ex.max(1, keepdims=True)).sum(1)
    return out


def matcher_combos(MF, names, excess):
    """Soft vessel / background attribution from cached matcher features."""
    f = dict(zip(names, MF.T))
    w_v = 1 / (1 + np.exp(-f["mt_margin_top"] / 0.25))            # P(vessel | margin), logistic
    out = {
        "fe_soft_vessel_share": f["mt_share_all"] * w_v,
        "fe_soft_bg_share": f["mt_share_all"] * (1 - w_v),
        "fe_vessel_frac_of_matched": f["mt_share_vessel"] / (f["mt_share_vessel"] + f["mt_share_bg"] + 1e-9),
        "fe_unexplained_excess": np.clip(excess["fe_excess_50"] - f["mt_share_all"], 0, 1),
        "fe_unexplained_frac": np.clip(excess["fe_excess_50"] - f["mt_share_all"], 0, 1) / (excess["fe_excess_50"] + 1e-9),
        "fe_vessel_share_x_fit": f["mt_share_vessel"] * np.exp(-f["mt_rms_top"]),
        "fe_margin_abs": np.abs(f["mt_margin_top"]),
        "fe_vessel_share_capped": np.minimum(f["mt_share_vessel_loose"], excess["fe_excess_min"]),
    }
    return out


def compute(X, MF, mt_names):
    ex = excess_features(X)
    co = matcher_combos(MF, mt_names, ex)
    names = list(ex) + list(co)
    return np.column_stack([ex[k] for k in ex] + [co[k] for k in co]), names
