"""Round 20 step 1: energy ceiling of exact excerpt recovery with a polynomial channel.

Given the TRUE excerpt shapes (vessel Tv, uncounted Td; pre-channel, from minute_sim parts),
fit M[m, b] ~ B_b + Hv_b Tv[m, b] + Hd_b Td[m, b] over observed minutes, with
10 log10 H_b = sum_{k<=K} c_k P_k(u_b) (Legendre in band index, as minute_sim._channel_gain),
B_b free per band (dB parameterised), relative residuals. Energy = sum Hv_b Tv[m, b].
Compared with: per-band free gains (fit_bandwise), and the true channel up to one gain.
Round 17 reference (m17, true shape): gain x tilt 0.147, per-band 0.059.

Usage: python -m src.analysis.r20_poly_oracle [variant] [n]
"""
import json
import os
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import least_squares

from src import config as C
from src.synth import dataset, minute_sim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r17_oracle_shape import fit_bandwise  # noqa: E402

N = C.N_MINUTES
NB = C.N_BANDS
U = np.linspace(-1.0, 1.0, NB)
DEGS = (0, 1, 2, 3, 4, 6, 11)
SIGMAS = (0.03, 0.1, 0.3)
SD = np.asarray(minute_sim.CHAN19)
MODE = os.environ.get("R20_MODE", "fit")
LEG = np.stack([np.polynomial.legendre.Legendre.basis(k)(U) for k in range(12)])   # (12, 25)


def fit_poly(M, obs, Tv, Td, K, Hv_true=None, sigma=None, cost=False):
    """Returns vessel energy. If Hv_true is given, the vessel channel shape is fixed (one gain)."""
    Mo = M[obs]; Tvo = Tv[obs]; Tdo = Td[obs]
    use_d = Tdo.sum() > 0
    kv = 1 if Hv_true is not None else K + 1
    kd = (K + 1) if use_d else 0
    quiet = Tvo.sum(1) + Tdo.sum(1)
    q = quiet <= np.quantile(quiet, 0.3)
    b0 = 10 * np.log10(np.median(Mo[q] if q.sum() >= 2 else Mo, 0))
    exc = np.clip(Mo - 10 ** (b0 / 10), 0, None)
    gv0 = 10 * np.log10(max(exc.sum(), 1e-30) / max(Tvo.sum() + Tdo.sum(), 1e-30))
    base_v = 10 * np.log10(Hv_true) if Hv_true is not None else 0.0

    def unpack(x):
        b = x[:NB]
        cv = x[NB:NB + kv]
        cd = x[NB + kv:NB + kv + kd]
        Lv = base_v + (cv[0] if Hv_true is not None else cv @ LEG[:kv])
        Ld = cd @ LEG[:kd] if kd else None
        return b, Lv, Ld

    def resid(x):
        b, Lv, Ld = unpack(x)
        P = 10 ** (b / 10)[None] + 10 ** (Lv / 10)[None] * Tvo
        if Ld is not None:
            P = P + 10 ** (Ld / 10)[None] * Tdo
        r = ((P - Mo) / Mo).ravel()
        if sigma is not None:      # MAP: Legendre coefficients k >= 1 ~ N(0, CHAN19[k-1]) dB, gain free
            pri = [x[NB + 1:NB + kv] / SD[:kv - 1]]
            if kd:
                pri.append(x[NB + kv + 1:NB + kv + kd] / SD[:kd - 1])
            r = np.r_[r, sigma * np.concatenate(pri)]
        return r

    x0 = np.r_[b0, gv0, np.zeros(kv - 1), (gv0 if kd else []), np.zeros(max(kd - 1, 0))]
    r = least_squares(resid, x0, method="trf", x_scale=1.0, max_nfev=400)
    _, Lv, _ = unpack(r.x)
    E = float((10 ** (Lv / 10)[None] * Tv[obs]).sum())
    return (E, float(r.cost)) if cost else E


def unit(P):
    """Scale each weighted candidate to max 1. Scores profile the gain out, so they are scale-free,
    but raw templates are tiny (~1e-15 x 1/M), which made den ~1e-30 and the +1e-30 guards bias
    the ranking (found 2026-11-16: true placement ranked in the thousands)."""
    return P / np.maximum(np.abs(P).reshape(len(P), -1).max(1), 1e-300)[:, None, None]


def rank_free(M, obs, Td, S):
    """Linear placement score: background + Td gain free per band, vessel gain free (>= 0) per band.
    Returns the residual sum of squares (relative errors) for every candidate shape in S."""
    Mo, w = M[obs], 1.0 / M[obs]
    n_o = obs.sum()
    yt = np.empty_like(Mo); Q = np.empty((NB, n_o, n_o))
    for b in range(NB):
        X = np.c_[np.ones(n_o), Td[obs, b]] if Td[obs, b].sum() > 0 else np.ones((n_o, 1))
        Xw = X * w[:, b, None]
        Q[b] = np.eye(n_o) - Xw @ np.linalg.pinv(Xw)
        yt[:, b] = Q[b] @ (Mo[:, b] * w[:, b])
    Pt = np.einsum("bij,njb->nib", Q, unit(S[:, obs] * w[None]))
    a = np.einsum("nib,ib->nb", Pt, yt); c = (Pt ** 2).sum(1) + 1e-30
    return (yt ** 2).sum() - np.where(a > 0, a ** 2 / c, 0.0).sum(1)


_g12 = np.linspace(-5.0, 5.0, 7); _g3 = np.linspace(-3.5, 3.5, 5)
HGRID = np.array([10 ** ((a * LEG[1] + b * LEG[2] + c * LEG[3]) / 10) for a in _g12 for b in _g12 for c in _g3])   # (245, 25)
RANK = os.environ.get("R20_RANK", "grid")


def rank_grid(M, obs, Td, S, H=HGRID):
    """Vessel = one gain x channel curve from the Legendre grid H; background and Td free per band."""
    Mo, w = M[obs], 1.0 / M[obs]
    n_o = obs.sum()
    yt = np.empty_like(Mo); Q = np.empty((NB, n_o, n_o))
    for b in range(NB):
        X = np.c_[np.ones(n_o), Td[obs, b]] if Td[obs, b].sum() > 0 else np.ones((n_o, 1))
        Xw = X * w[:, b, None]
        Q[b] = np.eye(n_o) - Xw @ np.linalg.pinv(Xw)
        yt[:, b] = Q[b] @ (Mo[:, b] * w[:, b])
    out = np.empty(len(S))
    for i in range(0, len(S), 4000):
        Pt = np.einsum("bij,njb->nib", Q, unit(S[i:i + 4000][:, obs] * w[None]))
        a = np.einsum("nib,ib->nb", Pt, yt)
        g = np.einsum("nib,nib->nb", Pt, Pt)                        # per-band |P_b|^2 (bands are separate residuals)
        num = a @ H.T                                                # (n, nh)
        den = g @ (H ** 2).T + 1e-30                                 # sum_b h_b^2 |P_b|^2 (was h'Gh with cross terms: bug)
        out[i:i + 4000] = (yt ** 2).sum() - np.where(num > 0, num ** 2 / den, 0.0).max(1)
    return out


def search(M, obs, Td, seg, Ks=(2, 4), top=20):
    from r17_offset_oracle import candidates
    S, meta = candidates(seg)
    sc = rank_grid(M, obs, Td, S) if RANK == "grid" else rank_free(M, obs, Td, S)
    idx = np.argsort(sc)[:top]
    out = {}
    for K in Ks:
        fits = [fit_poly(M, obs, S[j], Td, K, cost=True) for j in idx]
        j = int(np.argmin([f[1] for f in fits]))
        out[K] = (fits[j][0], S[idx[j]])
    out["rank1"] = S[idx[0]]
    return out


def chunk(seed, n, variant):
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = dataset.load_sources()
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    out = []
    while len(out) < n:
        p = {}
        c = rng.choice(vpool)
        W, y, pres, _ = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[rng.choice(dpool)], p)
        if not pres:
            continue
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        Tv = p["Tv"]
        Td = p.get("Td", np.zeros_like(M)) if p["Dc"].sum() > 0 else np.zeros_like(M)
        tot = M[obs].sum()
        if MODE == "search":
            row = dict(poly2=fit_poly(M, obs, Tv, Td, 2) / tot)
        else:
            Hv = p["Vc"][obs].sum(0) / np.maximum(Tv[obs].sum(0), 1e-30)       # true channel x gain per band
            Hv = np.where(Hv > 0, Hv, np.nan)
            Hv = np.where(np.isfinite(Hv), Hv, np.nanmedian(Hv))
            row = dict(y=y, bandwise=fit_bandwise(M, obs, Tv, Td) / tot,
                       true_chan=fit_poly(M, obs, Tv, Td, 11, Hv_true=Hv / Hv.mean()) / tot)
            for K in DEGS:
                row[f"poly{K}"] = fit_poly(M, obs, Tv, Td, K) / tot
            for sg in SIGMAS:
                row[f"map{sg:g}"] = fit_poly(M, obs, Tv, Td, 11, sigma=sg) / tot
        if MODE == "search":
            row = dict(y=y, true_poly2=row["poly2"])
            sr = search(M, obs, Td, clips[c].astype(float))
            tv = Tv.sum(1)
            for K in (2, 4):
                E, best = sr[K]
                row[f"search{K}"] = E / tot
                bv = best.sum(1)
                row[f"overlap{K}"] = float(np.minimum(tv / tv.sum(), bv / bv.sum()).sum())
        out.append(row)
    return out


def main(variant="m19", n=400, jobs=4):
    n = int(n)
    res = Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2000 + i, n // jobs, variant) for i in range(jobs))
    rows = [r for p in res for r in p]
    y = np.array([r["y"] for r in rows])
    rep = dict(variant=variant, n=len(y), mean_y=float(y.mean()))
    edges = [(1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]
    keys = (["true_poly2", "search2", "search4"] if MODE == "search" else
            ["bandwise", "true_chan"] + [f"poly{K}" for K in DEGS] + [f"map{sg:g}" for sg in SIGMAS])
    if MODE == "search":
        for K in (2, 4):
            ov = np.array([r[f"overlap{K}"] for r in rows])
            rep[f"overlap{K}"] = dict(median=round(float(np.median(ov)), 3), ge_0_9=round(float((ov >= 0.9).mean()), 3))
    for k in keys:
        p = np.clip(np.array([r[k] for r in rows]), 0, 1)
        rep[k] = dict(rmse=round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
                      by_y={f"{a:g}-{b:g}": round(float(np.sqrt(np.mean((p[(y >= a) & (y < b)] - y[(y >= a) & (y < b)]) ** 2))), 4)
                            for a, b in edges if ((y >= a) & (y < b)).any()})
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / f"round20_poly_oracle_{variant}{'_search' if MODE == 'search' else ''}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
