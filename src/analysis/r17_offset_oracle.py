"""Round 17: given the TRUE vessel clip (and the true uncounted shape Td), search the excerpt's
offset, phase and direction, then refit with the per-band model. Separates clip identification
from offset recovery. Compare with shape_bandwise in round17_oracle_shape_m17.json (true shape).

Excerpt = seg[s0:s0+k] (k = min(len, 60) 2 s segments), placed at minute m0 with phase a:
minutes m0, m0+1, m0+2 get segments [0, 30-a), [30-a, 60-a), [60-a, k).
Score per candidate: per-band least squares (relative error) of
M[m, b] ~ B_b + gd_b Td[m, b] + gv_b P[m, b] over observed minutes, with B_b, gd_b fitted
in closed form jointly (3x3 per band), vectorised over all candidates.
"""
import json
import os
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import matcher_v3
from src.synth import dataset, minute_sim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r17_oracle_shape import fit_bandwise  # noqa: E402

N = C.N_MINUTES
STEP = int(os.environ.get("R17_STEP", "2"))
ANCHOR = os.environ.get("R17_ANCHOR", "peaks")
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        from src.models import round9_match
        _LIB = round9_match.Library()
    return _LIB


def candidates(seg):
    """All (15, 25) shapes for every direction, s0, phase a and start minute m0."""
    out, meta = [], []
    for rev in (False, True):
        s = seg[::-1] if rev else seg
        L = len(s); k = min(L, 60)
        cs = np.r_[np.zeros((1, s.shape[1])), np.cumsum(s, 0)]
        for s0 in range(0, L - k + 1, STEP):
            for a in range(0, 30, STEP):
                cuts = [0, min(30 - a, k), min(60 - a, k), k]
                P = np.stack([(cs[s0 + cuts[i + 1]] - cs[s0 + cuts[i]]) / 30.0 for i in range(3)])  # (3, 25)
                for m0 in range(-2, N):
                    T = np.zeros((N, s.shape[1]))
                    for i in range(3):
                        if 0 <= m0 + i < N:
                            T[m0 + i] = P[i]
                    if T.sum() > 0:
                        out.append(T); meta.append((rev, s0, a, m0))
    return np.array(out), meta


WEIGHT = os.environ.get("R17_WEIGHT", "M")
TILTS = np.arange(-4.0, 4.01, 1.0)
H = 10 ** (TILTS[:, None] * np.log10(C.BAND_CENTRES_HZ / 1000.0)[None, :] / 10)   # (nt, 25)


def _unit(P):
    """Scale each weighted shape to max 1 (gains are profiled, so scores are scale-free).
    Raw templates are tiny, and the +1e-30 guards below otherwise bias the scores (2026-11-16)."""
    return P / np.maximum(np.abs(P).reshape(len(P), -1).max(1), 1e-300)[:, None, None]


def score(M, obs, Td, S):
    """Vessel channel = one gain x tilt (grid); background and uncounted gain free per band.
    Per-band nuisance columns [1, Td] are projected out (relative-error weights), then the
    shared gain is profiled: resid = |y~|^2 - max(0, sum h a)^2 / sum h^2 c, min over tilt."""
    Mo, w = M[obs], 1.0 / M[obs]
    n_o = obs.sum()
    yt = np.empty_like(Mo); Q = np.empty((25, n_o, n_o))
    for b in range(M.shape[1]):
        X = np.c_[np.ones(n_o), Td[obs, b]] if Td[obs, b].sum() > 0 else np.ones((n_o, 1))
        Xw = X * w[:, b, None]
        Q[b] = np.eye(n_o) - Xw @ np.linalg.pinv(Xw)
        yt[:, b] = Q[b] @ (Mo[:, b] * w[:, b])
    base = (yt ** 2).sum()
    Pw = _unit(S[:, obs] * w[None])                          # (n, n_o, 25), scale-free (see _unit)
    Pt = np.einsum("bij,njb->nib", Q, Pw)                    # projected shapes
    a = np.einsum("nib,ib->nb", Pt, yt)                      # (n, 25)
    c = (Pt ** 2).sum(1)                                     # (n, 25)
    num = a @ H.T; den = c @ (H ** 2).T + 1e-30              # (n, nt)
    red = np.where(num > 0, num ** 2 / den, 0.0)
    return base - red.max(1)


def local_search(M, obs, Td, S, meta, n_peaks=2, anchors=None):
    """Label-free localisation: anchor on the top excess minutes; score only nearby minutes,
    background fixed to the band-wise median of the remaining observed minutes."""
    Bm = np.median(M[obs], 0)
    ex = np.where(obs, np.clip(M - Bm, 0, None).sum(1), -1)
    peaks = np.argsort(ex)[::-1][:n_peaks] if anchors is None else np.unique(anchors)
    m0s = np.array([m[3] for m in meta])
    best = (np.inf, None)
    for k in peaks:
        sel = np.flatnonzero((m0s >= k - 2) & (m0s <= k))
        if not len(sel):
            continue
        loc = np.zeros(N, bool); loc[max(k - 3, 0):min(k + 4, N)] = True; loc &= obs
        rest = obs & ~loc
        B = np.median(M[rest], 0) if rest.sum() >= 3 else Bm
        Mo = M[loc]
        w = {"M": 1.0 / Mo, "B": np.broadcast_to(1.0 / B, Mo.shape), "gm": 1.0 / np.sqrt(Mo * B)}[WEIGHT]
        yv = (Mo - B) * w                                     # excess, relative
        Pw = _unit(S[sel][:, loc] * w[None])
        Tw = _unit((Td[loc] * w)[None])[0]
        # Both sources: one gain x tilt each (tilt grid H), joint nonnegative 2x2 LS per tilt pair.
        cvv = (Pw ** 2).sum(1); av = np.einsum("nib,ib->nb", Pw, yv)            # (n, 25)
        cvd = np.einsum("nib,ib->nb", Pw, Tw); cdd = (Tw ** 2).sum(0); ad = (Tw * yv).sum(0)
        Avv = cvv @ (H ** 2).T; bv = av @ H.T                                    # (n, nt)
        red = np.where(bv > 0, bv ** 2 / (Avv + 1e-30), 0.0)                     # vessel only
        if cdd.sum() > 0:
            Add = (H ** 2) @ cdd; bd = H @ ad                                     # (nt,)
            red_d = np.where(bd > 0, bd ** 2 / (Add + 1e-30), 0.0).max()
            Avd = np.einsum("nb,tb,ub->ntu", cvd, H, H)                          # (n, ntv, ntd)
            A11, A22 = Avv[:, :, None], Add[None, None, :]
            b1, b2 = bv[:, :, None], bd[None, None, :]
            det = A11 * A22 - Avd ** 2 + 1e-30
            gv = (A22 * b1 - Avd * b2) / det; gd = (A11 * b2 - Avd * b1) / det
            both = np.where((gv > 0) & (gd > 0), gv * b1 + gd * b2, 0.0).max((1, 2))
            red = np.maximum(np.maximum(red.max(1), red_d), both)
        else:
            red = red.max(1)
        sc = (yv ** 2).sum() - red
        j = int(np.argmin(sc))
        if sc[j] < best[0]:
            best = (sc[j], S[sel[j]], loc, B)
    return best[1:] if best[1] is not None else (np.zeros_like(M), obs, np.median(M[obs], 0))


def constrained_energy(M, loc, B, Td, T):
    """Vessel energy from the gain x tilt fit on the local minutes (both sources, NNLS over tilt pairs)."""
    from scipy.optimize import nnls
    Mo = M[loc]; w = np.broadcast_to(1.0 / B, Mo.shape) if WEIGHT == "B" else 1.0 / np.sqrt(Mo * B)
    y = ((Mo - B) * w).ravel()
    best = (np.inf, 0.0)
    for hv in H:
        for hd in (H if Td[loc].sum() > 0 else H[:1] * 0):
            A = np.c_[(T[loc] * hv * w).ravel(), (Td[loc] * hd * w).ravel()]
            x, r = nnls(A, y)
            if r < best[0]:
                best = (r, x[0] * (T * hv).sum())
    return best[1]


def fit_bandwise_abs(M, obs, Tv, Td):
    """Per band NNLS with unweighted (absolute) residuals: weights 1/B_b are constant per band."""
    from scipy.optimize import nnls
    E = 0.0
    for b in range(M.shape[1]):
        cols = [np.ones(obs.sum())]
        iv, id_ = Tv[obs, b].sum() > 0, Td[obs, b].sum() > 0
        if iv: cols.append(Tv[obs, b])
        if id_: cols.append(Td[obs, b])
        sc = M[obs, b].mean()
        x, _ = nnls(np.stack(cols, 1) / sc, M[obs, b] / sc)
        if iv: E += x[1] * Tv[:, b].sum()
    return E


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
        Td = p.get("Td", np.zeros_like(M)) if p["Dc"].sum() > 0 else np.zeros_like(M)
        S, meta = candidates(clips[c].astype(float))
        if ANCHOR == "v3":
            ev, _, _ = matcher_v3.analyse(W, _lib())
            anchors = [e["minute"] for e in ev] or None
        else:
            anchors = None
        best, loc, Bl = local_search(M, obs, Td, S, meta, anchors=anchors)
        # Overlap of best shape with the true shape (energy-weighted, per minute).
        tv, bv = p["Tv"].sum(1), best.sum(1)
        overlap = float(np.minimum(tv / tv.sum(), bv / bv.sum()).sum())
        out.append(dict(y=y, searched=fit_bandwise(M, obs, best, Td) / M.sum(),
                        true_shape=fit_bandwise(M, obs, p["Tv"], Td) / M.sum(), overlap=overlap,
                        searched_abs=fit_bandwise_abs(M, obs, best, Td) / M.sum(),
                        true_abs=fit_bandwise_abs(M, obs, p["Tv"], Td) / M.sum(),
                        searched_constr=constrained_energy(M, loc, Bl, Td, best) / M.sum(),
                        true_constr=constrained_energy(M, loc, Bl, Td, p["Tv"]) / M.sum(),
                        n_cand=len(S)))
    return out


def main(variant="m17", n=240, jobs=4):
    res = Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 1800 + i, n // jobs, variant) for i in range(jobs))
    rows = [r for p in res for r in p]
    y = np.array([r["y"] for r in rows])
    rep = dict(variant=variant, n=len(y), mean_y=float(y.mean()),
               overlap_median=float(np.median([r["overlap"] for r in rows])),
               overlap_ge_0_9=float(np.mean([r["overlap"] >= 0.9 for r in rows])))
    edges = [(1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]
    for k in ["searched", "true_shape", "searched_abs", "true_abs", "searched_constr", "true_constr"]:
        p = np.clip(np.array([r[k] for r in rows]), 0, 1)
        rep[k] = dict(rmse=round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
                      by_y={f"{a:g}-{b:g}": round(float(np.sqrt(np.mean((p[(y >= a) & (y < b)] - y[(y >= a) & (y < b)]) ** 2))), 4)
                            for a, b in edges if ((y >= a) & (y < b)).any()})
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / f"round17_offset_oracle_{variant}_{WEIGHT}_{ANCHOR}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["m17"]))
