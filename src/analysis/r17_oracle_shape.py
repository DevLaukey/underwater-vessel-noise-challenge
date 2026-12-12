"""Round 17 step 3b: how well can the share be recovered if each excerpt's SHAPE is known?

Shape = the unscaled (15, 25) trajectory of the vessel excerpt (Tv) and the uncounted
excerpt (Td): true clip, offset, direction. Channel and gain stay unknown. Per band b,
solve nonnegative weighted least squares over observed minutes:
    M[m, b] ~ B_b + gv_b * Tv[m, b] + gd_b * Td[m, b]
(per-band constant background, free per-band channel). Estimate = sum gv_b Tv / sum M.
Variants: rel (weights 1/M, relative error), plus 'gain1' with one scalar gain per source
and the true channel (shape = true Vc / Dc), to separate channel freedom from background drift.
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import nnls

from src import config as C
from src.synth import dataset, minute_sim


def fit_bandwise(M, obs, Tv, Td):
    gv = np.zeros(M.shape[1])
    for b in range(M.shape[1]):
        cols = [np.ones(obs.sum())]
        iv = Tv[obs, b].sum() > 0
        id_ = Td[obs, b].sum() > 0
        if iv: cols.append(Tv[obs, b])
        if id_: cols.append(Td[obs, b])
        A = np.stack(cols, 1)
        w = 1.0 / M[obs, b]
        x, _ = nnls(A * w[:, None], M[obs, b] * w)
        if iv: gv[b] = x[1]
    return (gv[None, :] * Tv).sum()


def fit_global(M, obs, Sv, Sd):
    """True channel known: one gain per source, per-band constant background (25 + 2 params)."""
    n, nb = obs.sum(), M.shape[1]
    A = np.zeros((n * nb, nb + 2))
    for b in range(nb):
        A[b * n:(b + 1) * n, b] = 1.0
    A[:, nb] = Sv[obs].T.ravel()
    A[:, nb + 1] = Sd[obs].T.ravel()
    y = M[obs].T.ravel()
    keep = [j for j in range(nb + 2) if A[:, j].any()]
    w = 1.0 / y
    x, _ = nnls(A[:, keep] * w[:, None], y * w)
    xs = np.zeros(nb + 2); xs[keep] = x
    return xs[nb] * Sv.sum()


X_LOG = np.log10(C.BAND_CENTRES_HZ / 1000.0)


def fit_smooth(M, obs, Tv, Td, K=4):
    """Smooth channel: polynomial of degree K-1 in log f (dB) per source; per-band background; dB residuals."""
    from scipy.optimize import least_squares
    nb = M.shape[1]
    Pb = np.vstack([X_LOG ** k for k in range(K)])                     # (K, nb)
    srcs = [T for T in (Tv, Td) if T[obs].sum() > 0]
    if not srcs:
        return 0.0
    Mo = M[obs]; Rdb = 10 * np.log10(Mo)
    Ts = [T[obs] for T in srcs]
    b0 = np.percentile(Rdb, 25, axis=0)
    x0 = [b0]
    for T in Ts:   # start: source gain so its peak cell explains half the excess
        r = np.clip(Mo - 10 ** (b0 / 10), 1e-30, None).sum() / max(T.sum(), 1e-30)
        x0.append(np.r_[10 * np.log10(max(r, 1e-30)), np.zeros(K - 1)])
    x0 = np.concatenate(x0)

    def model(x):
        out = np.repeat(10 ** (x[:nb] / 10)[None, :], len(Mo), 0)
        for i, T in enumerate(Ts):
            c = x[nb + i * K: nb + (i + 1) * K]
            out = out + T * 10 ** ((c @ Pb) / 10)[None, :]
        return out

    sol = least_squares(lambda x: (10 * np.log10(model(x)) - Rdb).ravel(), x0, method="trf", x_scale=1.0, max_nfev=300)
    if Tv[obs].sum() <= 0:
        return 0.0
    c = sol.x[nb:nb + K]
    return float((Tv * 10 ** ((c @ Pb) / 10)[None, :]).sum())


def fit_tilt(M, obs, Tv, Td, grid=np.arange(-6.0, 6.01, 1.0), full=False):
    """Channel = gain x tilt only (per source); tilt on a grid, gains + flat background by NNLS (relative error)."""
    best = (np.inf, 0.0)
    gd_grid = grid if Td[obs].sum() > 0 else [0.0]
    def solve(tv, td):
        Sv = Tv * 10 ** (tv * X_LOG / 10)[None, :]
        Sd = Td * 10 ** (td * X_LOG / 10)[None, :]
        n, nb = obs.sum(), M.shape[1]
        A = np.zeros((n * nb, nb + 2))
        for b in range(nb):
            A[b * n:(b + 1) * n, b] = 1.0
        A[:, nb], A[:, nb + 1] = Sv[obs].T.ravel(), Sd[obs].T.ravel()
        y = M[obs].T.ravel(); w = 1.0 / y
        keep = [j for j in range(nb + 2) if A[:, j].any()]
        x, r = nnls(A[:, keep] * w[:, None], y * w)
        xs = np.zeros(nb + 2); xs[keep] = x
        return r, (xs[nb] * Sv.sum(), xs[nb] * 10 ** (tv * X_LOG / 10), xs[nb + 1] * 10 ** (td * X_LOG / 10))
    if Tv[obs].sum() <= 0:
        return (0.0, None, None) if full else 0.0
    for tv in grid:
        for td in gd_grid:
            r, e = solve(tv, td)
            if r < best[0]:
                best = (r, e, tv, td)
    for tv in best[2] + np.arange(-0.75, 0.76, 0.25):
        for td in ([best[3]] if Td[obs].sum() <= 0 else best[3] + np.arange(-0.75, 0.76, 0.25)):
            r, e = solve(tv, td)
            if r < best[0]:
                best = (r, e, tv, td)
    return best[1] if full else best[1][0]


def fit_ridge(M, obs, Tv, Td, lam):
    """Per-band gains shrunk (relative ridge) toward the tilt-model gains."""
    e0, g0v, g0d = fit_tilt(M, obs, Tv, Td, full=True)
    if g0v is None:
        return 0.0
    gv = np.zeros(M.shape[1])
    for b in range(M.shape[1]):
        cols, prior = [np.ones(obs.sum())], [0.0]
        iv, id_ = Tv[obs, b].sum() > 0, Td[obs, b].sum() > 0
        if iv: cols.append(Tv[obs, b]); prior.append(g0v[b])
        if id_: cols.append(Td[obs, b]); prior.append(g0d[b])
        A = np.stack(cols, 1); w = 1.0 / M[obs, b]
        Aw, yw = A * w[:, None], M[obs, b] * w
        R, t = [], []
        for j in range(1, len(prior)):
            if prior[j] > 0:
                row = np.zeros(len(prior)); row[j] = np.sqrt(lam) / prior[j]; R.append(row); t.append(np.sqrt(lam))
        if R:
            Aw, yw = np.vstack([Aw, np.array(R)]), np.r_[yw, t]
        x, _ = nnls(Aw, yw)
        if iv: gv[b] = x[1]
    return float((gv[None, :] * Tv).sum())


def chunk(seed, n, variant):
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = SRC
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    out = []
    for _ in range(n):
        p = {}
        W, y, pres, _ = minute_sim.simulate_one(bg[rng.choice(full)], clips[rng.choice(vpool)], rng, cfg,
                                                clips[rng.choice(dpool)], p)
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        Tv = p.get("Tv", np.zeros_like(M)) if pres else np.zeros_like(M)
        Td = p.get("Td", np.zeros_like(M)) if p["Dc"].sum() > 0 else np.zeros_like(M)
        r = dict(y=y)
        r["shape_bandwise"] = fit_bandwise(M, obs, Tv, Td) / M.sum()
        r["shape_true_channel"] = fit_global(M, obs, p["Vc"], p["Dc"]) / M.sum()
        # Same, no uncounted source in the model (what if Td were missed entirely).
        r["shape_bandwise_noD"] = fit_bandwise(M, obs, Tv, np.zeros_like(M)) / M.sum()
        for lam in (0.3, 1.0, 3.0, 10.0):
            r[f"ridge{lam}"] = fit_ridge(M, obs, Tv, Td, lam) / M.sum()
        out.append(r)
    return out


SRC = None


def _init_and_chunk(seed, n, variant):
    global SRC
    if SRC is None:
        SRC = dataset.load_sources()
    return chunk(seed, n, variant)


def main(variant="m17", n=440):
    res = Parallel(n_jobs=4)(delayed(_init_and_chunk)(C.SEED + 1700 + i, n // 4, variant) for i in range(4))
    rows = [r for p in res for r in p]
    y = np.array([r["y"] for r in rows])
    edges = [(0, 1e-9), (1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]
    rep = dict(variant=variant, n=len(y), mean_y=float(y.mean()))
    for k in ["shape_bandwise", "shape_true_channel", "shape_bandwise_noD", "ridge0.3", "ridge1.0", "ridge3.0", "ridge10.0"]:
        p = np.clip(np.array([r[k] for r in rows]), 0, 1)
        rep[k] = dict(rmse=round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
                      by_y={f"{a:g}-{b:g}": round(float(np.sqrt(np.mean((p[(y >= a) & (y < b)] - y[(y >= a) & (y < b)]) ** 2))), 4)
                            for a, b in edges if ((y >= a) & (y < b)).any()})
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / f"round17_oracle_ridge_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["m17"]))
