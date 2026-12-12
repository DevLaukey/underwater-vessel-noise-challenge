"""Round 17 step 3: oracle ceilings on simulated windows with ground-truth parts.

Every estimate gets PERFECT vessel-vs-uncounted attribution per minute (true V/(V+D)),
so what remains is the error from estimating the added energy itself:
  a_true_bg        excess over the true per-minute background total      (should be ~0)
  b_clean_median   excess over the band-wise median of truly clean minutes (perfect detection)
  c_v3_uncovered   excess over v3's own background (median of minutes no v3 event covers)
  d_v3_template    v3 fitted event energy (best fit), oracle fraction per event's minutes
  e_v3_tmpl_vessel v3 vessel-template energy for every event, oracle fraction
plus the round-16-like hard call and the true share for reference.
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import matcher_v3
from src.synth import minute_dataset

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        from src.models import round9_match
        _LIB = round9_match.Library()
    return _LIB


def refit_bandwise(M, obs, shapes):
    """Joint per-band NNLS: M[:, b] ~ B_b + sum_j g_jb * S_j[:, b]; returns refit energy per source."""
    from scipy.optimize import nnls
    E = np.zeros(len(shapes))
    for b in range(M.shape[1]):
        cols = [np.ones(obs.sum())]; idx = []
        for j, S in enumerate(shapes):
            if S[obs, b].sum() > 0:
                cols.append(S[obs, b]); idx.append(j)
        if not idx:
            continue
        A = np.stack(cols, 1); w = 1.0 / M[obs, b]
        x, _ = nnls(A * w[:, None], M[obs, b] * w)
        for k, j in enumerate(idx):
            E[j] += x[k + 1] * shapes[j][:, b].sum()
    return E


def one(W, P, clip=-1):
    Bt, Dt, Vt = P
    obs = np.isfinite(W).all(1)
    M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
    Mm, Mtot = M.sum(1), M.sum()
    A = Vt + Dt
    fv = np.where(A > 0, Vt / np.maximum(A, 1e-30), 0.0)        # oracle vessel fraction per minute
    out = dict(y=float(Vt.sum() / Mtot))
    out["a_true_bg"] = float((np.clip(Mm - Bt, 0, None) * fv).sum() / Mtot)
    clean = obs & (A <= 1e-6 * np.maximum(Bt, 1e-30))
    if clean.sum() >= 2:
        Bc = np.median(M[clean], 0)
        out["b_clean_median"] = float((np.clip(M - Bc, 0, None).sum(1) * fv).sum() / Mtot)
        out["b_clean_median_minute"] = float((np.clip(Mm - Bc.sum(), 0, None) * fv).sum() / Mtot)
    else:
        out["b_clean_median"] = out["b_clean_median_minute"] = np.nan
    out["n_clean"] = int(clean.sum())
    ev, _, _ = matcher_v3.analyse(W, lib())
    cov = np.zeros(C.N_MINUTES, bool)
    d = e = hard = 0.0
    for x in ev:
        cov[x["mins"]] = True
        m = x["mins"]
        f = float(Vt[m].sum() / max(A[m].sum(), 1e-30)) if A[m].sum() > 0 else 0.0
        d += f * x["energy"]
        e += f * x["energy_vessel"]
        if np.sqrt(x["err_vessel"]) <= np.sqrt(x["err_bg"]):
            hard += x["energy_vessel"]
    Bu = matcher_v3._background(M, obs, cov)
    if ev:
        best = [x["V_vessel"] if x["kind"] == "vessel" else x["V_bg"] for x in ev]
        Eb = refit_bandwise(M, obs, best)
        Ev = refit_bandwise(M, obs, [x["V_vessel"] for x in ev])
        f_bw = g_bw = 0.0
        for x, eb, evv in zip(ev, Eb, Ev):
            m = x["mins"]
            f = float(Vt[m].sum() / max(A[m].sum(), 1e-30)) if A[m].sum() > 0 else 0.0
            f_bw += f * eb; g_bw += f * evv
        out["f_bw_refit"] = f_bw / Mtot
        out["g_bw_refit_vshape"] = g_bw / Mtot
    else:
        out["f_bw_refit"] = out["g_bw_refit_vshape"] = 0.0
    out["c_v3_uncovered"] = float((np.clip(M - Bu, 0, None).sum(1) * fv).sum() / Mtot)
    out["d_v3_template"] = d / Mtot
    out["e_v3_tmpl_vessel"] = e / Mtot
    out["v3_hard_call"] = hard / Mtot
    # Energy bookkeeping: true added energy covered vs missed by v3 events.
    out["frac_added_uncovered"] = float(A[~cov].sum() / max(A.sum(), 1e-30)) if A.sum() > 0 else 0.0
    out["n_events"] = len(ev)
    out["true_clip_hit"] = float(any(x["clip_vessel"] == clip for x in ev)) if Vt.sum() > 0 else np.nan
    return out


def chunk(X, P, cl):
    return [one(W, p, c) for W, p, c in zip(X, P, cl)]


def main(variant="m11", per_block=40, seed=C.SEED + 1717):
    d = minute_dataset.generate(variant, per_block, seed=seed, with_parts=True)
    X, P = d["X"].astype(float), d["parts"].astype(float)
    print(variant, len(X), "windows", flush=True)
    res = Parallel(n_jobs=5)(delayed(chunk)(X[i:i + 50], P[i:i + 50], d["clip"][i:i + 50]) for i in range(0, len(X), 50))
    rows = [r for p in res for r in p]
    y = np.array([r["y"] for r in rows])
    keys = ["a_true_bg", "b_clean_median", "b_clean_median_minute", "c_v3_uncovered", "d_v3_template",
            "e_v3_tmpl_vessel", "v3_hard_call", "f_bw_refit", "g_bw_refit_vshape"]
    edges = [(0, 1e-9), (1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]
    rep = dict(variant=variant, n=len(y), mean_y=float(y.mean()),
               mean_frac_added_uncovered=float(np.mean([r["frac_added_uncovered"] for r in rows])),
               true_clip_recall_by_y={f"{a:g}-{b:g}": round(float(np.nanmean([r["true_clip_hit"] for r in rows if a <= r["y"] < b])), 3) for a, b in [(1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]},
               mean_clean_minutes=float(np.mean([r["n_clean"] for r in rows])))
    for k in keys:
        p = np.array([r[k] for r in rows])
        ok = np.isfinite(p)
        rep[k] = dict(rmse=round(float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))), 4), n=int(ok.sum()),
                      by_y={f"{a:g}-{b:g}": round(float(np.sqrt(np.mean((p[ok & (y >= a) & (y < b)] - y[ok & (y >= a) & (y < b)]) ** 2))), 4)
                            for a, b in edges if (ok & (y >= a) & (y < b)).any()},
                      bias_y_ge_0_6=round(float(np.mean(p[ok & (y >= .6)] - y[ok & (y >= .6)])), 4) if (ok & (y >= .6)).any() else None)
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / f"round17_ceiling2_{variant}_deg{matcher_v3.CHAN_DEG}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["m11"]))
