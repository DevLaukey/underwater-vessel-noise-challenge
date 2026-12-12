"""Matcher v4: source identity from the template, energy from the observed excess.

v3 reports each event's energy as its fitted template (clip spectrum, gain, tilt),
which extrapolates the channel into low bands where most of the energy lies. Here
the v3 events only attribute cells to sources. A cell's added energy is its excess
over the uncovered-minute background where that excess is clear, and the template
elsewhere. Uncovered minutes also measure how much the background itself moves.
"""
from __future__ import annotations

import numpy as np

from src import config as C
from src.models import matcher_v3 as v3

LF = C.BAND_CENTRES_HZ < 500
HF = C.BAND_CENTRES_HZ >= 1000
CLEAR_DB = 3.0
FEATURE_NAMES = ["v4_excess_vessel", "v4_hybrid_vessel", "v4_hybrid_bg", "v4_template_vessel", "v4_hybrid_vessel_lf",
                 "v4_hybrid_vessel_hf", "v4_excess_covered", "v4_excess_uncovered", "v4_excess_uncovered_lf",
                 "v4_lf_excess_over_template", "v4_hf_excess_over_template", "v4_covered_frac", "v4_clear_frac",
                 "v4_uncovered_lf_spread"]


def _log_ratio(a, b):
    return float(np.log10(max(a, 1e-30) / max(b, 1e-30))) if b > 0 else 0.0


def decompose(W, events):
    """Per-cell arrays for one window given v3 events: observed P, background B, excess X, Tv, Tb, covered."""
    obs = np.isfinite(W).all(1)
    P = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
    Tv, Tb = np.zeros_like(P), np.zeros_like(P)
    cov = np.zeros(C.N_MINUTES, bool)
    for e in events:
        if np.sqrt(e["err_vessel"]) <= np.sqrt(e["err_bg"]):
            Tv += e["V_vessel"]
        else:
            Tb += e["V_bg"]
        cov[e["mins"]] = True
    free = obs & ~cov
    B = np.percentile(P[free], 50, axis=0) if free.sum() >= 4 else np.percentile(P[obs], 25, axis=0)
    X = np.where(obs[:, None], np.maximum(P - B, 0.0), 0.0)
    return obs, P, B, X, Tv, Tb, cov, free


def features(W, lib):
    events, M, _ = v3.analyse(W, lib)
    obs, P, B, X, Tv, Tb, cov, free = decompose(W, events)
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    if free.sum():
        f["v4_excess_uncovered"] = X[free].sum() / M
        f["v4_excess_uncovered_lf"] = X[free][:, LF].sum() / M
        f["v4_uncovered_lf_spread"] = float(np.std(10 * np.log10(np.maximum(P[free][:, LF].sum(1), 1e-30))))
    f["v4_covered_frac"] = float(cov[obs].mean())
    if not events:
        return [f[k] for k in FEATURE_NAMES]
    T = Tv + Tb
    fv = np.divide(Tv, T, out=np.zeros_like(T), where=T > 0)
    clear = (P > B * 10 ** (CLEAR_DB / 10)) & (T > 0)
    Hv = np.where(clear, X * fv, Tv)
    Hb = np.where(clear, X * (1 - fv), Tb)
    f.update(v4_excess_vessel=(X * fv).sum() / M, v4_hybrid_vessel=Hv.sum() / M, v4_hybrid_bg=Hb.sum() / M,
             v4_template_vessel=Tv.sum() / M, v4_hybrid_vessel_lf=Hv[:, LF].sum() / M, v4_hybrid_vessel_hf=Hv[:, HF].sum() / M,
             v4_excess_covered=X[cov].sum() / M, v4_clear_frac=float(clear.sum() / max((T > 0).sum(), 1)),
             v4_lf_excess_over_template=_log_ratio(X[:, LF][T[:, LF] > 0].sum(), T[:, LF].sum()),
             v4_hf_excess_over_template=_log_ratio(X[:, HF][T[:, HF] > 0].sum(), T[:, HF].sum()))
    return [f[k] for k in FEATURE_NAMES]
