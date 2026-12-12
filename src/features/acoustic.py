"""Per-window acoustic features from a (n, 15, 25) dB cube with NaN minutes.

All averaging/summing of levels is done in linear energy (10^(L/10)) and only
over observed cells; missing minutes are never treated as silence. Every
feature is a fixed per-window transformation (no statistics are learned from
any dataset), so the same code is applied to synthetic and test windows.

Feature families (used for ablations):
  level     absolute window level (energy-mean dB, broadband and per band)
  shape     normalised spectral shape, slope, centroid, entropy, region ratios
  bandstat  per-band temporal statistics relative to the band's energy mean
  temporal  broadband time-series statistics, onset/offset steps, co-modulation
  physics   excess-energy-over-floor share estimators
  rawnorm   the 375 cells relative to the window energy mean (with NaN)
  meta      missing-minute count
"""
from __future__ import annotations

import numpy as np

from src import config as C

LOGF = np.log10(C.BAND_CENTRES_HZ)
LOW = slice(0, 9)     # 31.6 - 199.5 Hz
MID = slice(9, 17)    # 251 - 1585 Hz
HIGH = slice(17, 25)  # 1995 - 7943 Hz
FAMILIES = ("level", "shape", "bandstat", "temporal", "physics", "rawnorm", "meta")


def _db(e):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(e)


def _nanmean_e(E, axis):
    return np.nanmean(E, axis=axis)


def _nanquantile_axis1(A, q):
    """Fast quantile along axis 1 ignoring NaN (linear interpolation)."""
    S = np.sort(np.where(np.isnan(A), np.inf, A), axis=1)
    cnt = np.isfinite(A).sum(1, keepdims=True)
    pos = np.maximum(cnt - 1, 0) * q / 100.0
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(cnt - 1, 0))
    w = pos - lo
    a = np.take_along_axis(S, lo, 1)
    b = np.take_along_axis(S, hi, 1)
    with np.errstate(invalid="ignore"):
        out = a * (1 - w) + np.where(w > 0, b, 0) * w
    return np.where(cnt > 0, out, np.nan)[:, 0]


def compute(cube, families=FAMILIES):
    cube = np.asarray(cube, dtype=np.float64)
    n = cube.shape[0]
    E = np.power(10.0, cube / 10.0)  # NaN propagates
    obs = np.isfinite(cube).all(2)   # observed minutes
    feats = {}

    band_e = _nanmean_e(E, 1)                     # (n, 25) energy-mean per band
    tot_e = np.nansum(band_e, 1)                  # (n,)
    win_db = _db(tot_e)
    minute_e = np.where(obs, np.nansum(E, 2), np.nan)  # (n, 15) broadband per minute
    minute_db = _db(minute_e)

    if "level" in families:
        feats["level_win_db"] = win_db
        for b in range(C.N_BANDS):
            feats[f"level_b{b:02d}"] = _db(band_e[:, b])

    shape_db = _db(band_e / tot_e[:, None])       # (n, 25)
    if "shape" in families:
        for b in range(C.N_BANDS):
            feats[f"shape_b{b:02d}"] = shape_db[:, b]
        # Least-squares spectral slope of band levels vs log10 f (dB/decade).
        x = LOGF - LOGF.mean()
        lev = _db(band_e)
        feats["shape_slope"] = (lev - lev.mean(1, keepdims=True)) @ x / (x @ x)
        p = band_e / tot_e[:, None]
        feats["shape_centroid_logf"] = p @ LOGF
        feats["shape_spread_logf"] = np.sqrt(np.maximum(p @ LOGF ** 2 - (p @ LOGF) ** 2, 0))
        feats["shape_entropy"] = -(p * np.log(p)).sum(1) / np.log(C.N_BANDS)
        for nm, s in [("low", LOW), ("mid", MID), ("high", HIGH)]:
            feats[f"shape_frac_{nm}"] = _db(band_e[:, s].sum(1) / tot_e)
        feats["shape_high_minus_low"] = feats["shape_frac_high"] - feats["shape_frac_low"]
        # Per-minute slope variability (passage changes spectral tilt over time).
        Ldb = cube - np.nanmean(cube, 2, keepdims=True)
        ms = Ldb @ x / (x @ x)
        feats["shape_minute_slope_std"] = np.nanstd(ms, 1)
        feats["shape_minute_slope_range"] = np.nanmax(ms, 1) - np.nanmin(ms, 1)
        mh = np.where(obs, _db(np.nansum(E[:, :, HIGH], 2) / np.nansum(E[:, :, LOW], 2)), np.nan)
        feats["shape_minute_hilo_std"] = np.nanstd(mh, 1)
        feats["shape_minute_hilo_range"] = np.nanmax(mh, 1) - np.nanmin(mh, 1)

    if "bandstat" in families:
        rel = cube - _db(band_e)[:, None, :]      # dB relative to band energy-mean
        for b in range(C.N_BANDS):
            r = rel[:, :, b]
            feats[f"bandstat_min_b{b:02d}"] = np.nanmin(r, 1)
            feats[f"bandstat_std_b{b:02d}"] = np.nanstd(r, 1)
            feats[f"bandstat_max_b{b:02d}"] = np.nanmax(r, 1)

    if "temporal" in families:
        m = minute_db
        med = _nanquantile_axis1(m, 50)
        feats["temporal_range"] = np.nanmax(m, 1) - np.nanmin(m, 1)
        feats["temporal_std"] = np.nanstd(m, 1)
        feats["temporal_max_minus_med"] = np.nanmax(m, 1) - med
        feats["temporal_med_minus_min"] = med - np.nanmin(m, 1)
        d = np.diff(m, axis=1)
        feats["temporal_absdiff_mean"] = np.nanmean(np.abs(d), 1)
        feats["temporal_absdiff_max"] = np.nanmax(np.abs(d), 1)
        feats["temporal_n_above_med3"] = np.nansum(m > med[:, None] + 3, 1)
        t = np.arange(C.N_MINUTES, dtype=float)
        tt = np.where(obs, t, np.nan)
        tc = tt - np.nanmean(tt, 1, keepdims=True)
        mc = m - np.nanmean(m, 1, keepdims=True)
        feats["temporal_trend"] = np.nansum(tc * mc, 1) / np.nansum(tc ** 2, 1)
        a, b = mc[:, :-1], mc[:, 1:]
        feats["temporal_lag1"] = np.nansum(a * b, 1) / np.sqrt(np.nansum(a ** 2, 1) * np.nansum(b ** 2, 1) + 1e-12)
        # Largest single-step spectral change (onset/offset of an added source).
        sd = np.sqrt(np.nanmean(np.diff(cube, axis=1) ** 2, 2))
        feats["temporal_specstep_max"] = np.nanmax(sd, 1)
        feats["temporal_specstep_mean"] = np.nanmean(sd, 1)
        # Co-modulation: mean correlation between band time series (shared driver).
        z = cube - np.nanmean(cube, 1, keepdims=True)
        z = z / (np.nanstd(cube, 1, keepdims=True) + 1e-6)
        zz = np.where(np.isfinite(z), z, 0.0)
        corr = np.einsum("nti,ntj->nij", zz, zz) / np.maximum(obs.sum(1), 1)[:, None, None]
        iu = np.triu_indices(C.N_BANDS, 1)
        feats["temporal_comod_mean"] = corr[:, iu[0], iu[1]].mean(1)
        for nm, s in [("low", LOW), ("high", HIGH)]:
            c = corr[:, s, s]
            k = c.shape[1]
            feats[f"temporal_comod_{nm}"] = (c.sum((1, 2)) - k) / (k * (k - 1))

    if "physics" in families:
        # Share of window energy above a per-band temporal floor: what a
        # transient addition would contribute if the background were stationary.
        for nm, q in [("min", 0), ("p25", 25), ("p50", 50)]:
            floor = _nanquantile_axis1(E, q) if q else np.nanmin(E, 1)
            excess = np.clip(E - floor[:, None, :], 0, None)
            feats[f"physics_excess_{nm}"] = np.nansum(excess, (1, 2)) / np.nansum(E, (1, 2))
            for rn, s in [("low", LOW), ("mid", MID), ("high", HIGH)]:
                feats[f"physics_excess_{nm}_{rn}"] = (
                    np.nansum(excess[:, :, s], (1, 2)) / np.nansum(E[:, :, s], (1, 2)))

    if "rawnorm" in families:
        rn = cube - win_db[:, None, None]
        for m in range(C.N_MINUTES):
            for b in range(C.N_BANDS):
                feats[f"rawnorm_m{m:02d}_b{b:02d}"] = rn[:, m, b]

    if "meta" in families:
        feats["meta_n_missing"] = (~obs).sum(1).astype(float)

    names = list(feats)
    X = np.column_stack([feats[k] for k in names]).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, names


def family_of(name):
    return name.split("_", 1)[0]
