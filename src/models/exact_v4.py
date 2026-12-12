"""Round 21: exact excerpt recovery with a polynomial channel (production version of round 20).

Round 20 (simulation, m19, true clip given): ranking every placement of the clip by a linear
score (one gain x a Legendre channel-curve grid, per-band background profiled out) and refining
the top few with a degree-2 channel fit gives RMSE 0.029, against 0.026 with the true placement.

Here the clip is not given. Per window:
  1. matcher_v3 (use V3_CHAN_DEG=3) finds up to MAX_EV events and, per event, candidate clips of
     each kind (vessel recordings, background recordings), best joint fit first;
  2. for each event and each of the top KC clips per kind, every 2-minute placement covering the
     event minute is ranked by the grid score; the top TOP placements over all clips of a kind are
     refined by a joint fit (all events, degree-2 channels) and the best is kept per kind;
  3. kinds are assigned by enumerating all 2^n event labelings with a joint degree-2 fit; the
     vessel share is the fitted vessel energy over the mixture energy.
Features: share and cost under the best labeling, the best all-uncounted cost (share 0), margins.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
from scipy.optimize import least_squares

from src import config as C
from src.models import matcher_v3

N = C.N_MINUTES
NB = C.N_BANDS
U = np.linspace(-1.0, 1.0, NB)
LEG = np.stack([np.polynomial.legendre.Legendre.basis(k)(U) for k in range(4)])
_g12 = np.linspace(-5.0, 5.0, 7); _g3 = np.linspace(-3.5, 3.5, 5)
HGRID = np.array([10 ** ((a * LEG[1] + b * LEG[2] + c * LEG[3]) / 10) for a in _g12 for b in _g12 for c in _g3])
H32, H232 = HGRID.astype(np.float32), (HGRID ** 2).astype(np.float32)
KC = int(os.environ.get("X4_KC", "3"))          # clips per kind per event
# Round 22: "clip" ranks candidates per CLIP (matcher_v3 cand_*_clip: best 1-minute entry per clip);
# "entry" (round 21) used the top K_PER_KIND entries, which collapse to 1-3 distinct clips.
CAND = os.environ.get("X4_CAND", "entry")
KCV = int(os.environ.get("X4_KCV", "10"))       # vessel clips per event (CAND=clip)
KCB = int(os.environ.get("X4_KCB", "4"))        # background clips per event (CAND=clip)
TOP = int(os.environ.get("X4_TOP", "6"))        # placements refined per kind per event
MAX_EV = int(os.environ.get("X4_MAX_EV", "3"))
DEG = int(os.environ.get("X4_DEG", "2"))
STEP = int(os.environ.get("X4_STEP", "1"))
# Round 22e: background model in fit_multi ("const" = per-band constant, round 21; "rank1" = per-band
# profile x per-minute level) and searching all background-class recordings for uncounted events.
BG = os.environ.get("X4_BG", "const")
D_ALL = os.environ.get("X4_D_ALL", "0") == "1"

FEATURE_NAMES = ["x4_share", "x4_cost", "x4_cost0", "x4_margin0", "x4_share_allv", "x4_cost_allv",
                 "x4_n_ev", "x4_n_v", "x4_share_top", "x4_margin_top", "x4_cost_base"]


def placements(seg, k):
    """All 2-minute excerpt placements of clip seg (n_seg, 25) whose span covers minute k.
    Returns compact blocks P (n, 3, 25) (minutes m0, m0+1, m0+2) and start minutes m0 (n,)."""
    Ps, m0s = [], []
    for rev in (False, True):
        s = seg[::-1] if rev else seg
        L = len(s); n = min(L, 60)
        cs = np.r_[np.zeros((1, s.shape[1])), np.cumsum(s, 0)]
        s0 = np.arange(0, L - n + 1, STEP)[:, None]
        a = np.arange(0, 30, STEP)[None, :]
        c1 = np.minimum(30 - a, n); c2 = np.minimum(60 - a, n)
        P = np.stack([cs[s0 + c1] - cs[s0], cs[s0 + c2] - cs[s0 + c1], np.broadcast_to(cs[s0 + n], (len(s0.ravel()), a.size, 25)) - cs[s0 + c2]], 2) / 30.0
        P = P.reshape(-1, 3, s.shape[1])
        for m0 in range(k - 2, k + 1):
            keep = P[:, k - m0].sum(1) > 0
            Ps.append(P[keep]); m0s.append(np.full(keep.sum(), m0))
    return np.concatenate(Ps), np.concatenate(m0s)


def to_full(P, m0):
    T = np.zeros((N, P.shape[-1]))
    for i in range(3):
        if 0 <= m0 + i < N:
            T[m0 + i] = P[i]
    return T


def rank_grid(M, obs, P, m0s):
    """Residual SS (relative errors) of B_b + g * h(curve) * T, B_b profiled out per band, minimised over
    the curve grid, for compact placements (P, m0s). Uses only the 3 rows each placement touches:
    a_b = P_b . c_b and |Pt_b|^2 = P_b' G_b P_b. num^2/den is scale-invariant, so no epsilon guard
    (round 20 bug: a +1e-30 guard against den ~1e-30 distorted the ranking)."""
    oi = np.flatnonzero(obs)
    Mo, w = M[oi], 1.0 / M[oi]
    n_o = len(oi)
    pos = np.full(N, -1); pos[oi] = np.arange(n_o)
    yt = np.empty_like(Mo); Q = np.empty((NB, n_o, n_o))
    for b in range(NB):
        Xw = w[:, b, None]
        Q[b] = np.eye(n_o) - Xw @ np.linalg.pinv(Xw)
        yt[:, b] = Q[b] @ (Mo[:, b] * w[:, b])
    base = (yt ** 2).sum()
    out = np.full(len(P), base)
    H2 = HGRID ** 2
    for m0 in np.unique(m0s):
        sel = np.flatnonzero(m0s == m0)
        Z = np.zeros((NB, n_o, 3))                       # Q columns of the 3 rows, times their weights
        for i in range(3):
            r = m0 + i
            if 0 <= r < N and pos[r] >= 0:
                Z[:, :, i] = Q[:, :, pos[r]] * w[pos[r]][:, None]
        c = np.einsum("bji,jb->ib", Z, yt)               # (3, 25)
        G = np.einsum("bji,bjk->bik", Z, Z)              # (25, 3, 3)
        # Rescale to O(1) (G ~ 1/M^2 ~ 1e-24): num^2/den is invariant under G/s, c/sqrt(s), and
        # this keeps the float32 grid step and its tiny den floor harmless.
        sc = max(float(np.abs(G).max()), 1e-300)
        G = G / sc; c = c / np.sqrt(sc)
        for i0 in range(0, len(sel), 20000):
            Pk = P[sel[i0:i0 + 20000]]                   # (n, 3, 25)
            Pk = Pk / np.maximum(Pk.reshape(len(Pk), -1).max(1), 1e-300)[:, None, None]
            a = np.einsum("nib,ib->nb", Pk, c)
            g = np.einsum("nib,bik,nkb->nb", Pk, G, Pk)
            num = a.astype(np.float32) @ H32.T; den = g.astype(np.float32) @ H232.T
            np.maximum(num, 0, out=num); num *= num; den += np.float32(1e-30); num /= den
            out[sel[i0:i0 + 20000]] = base - num.max(1)
    return out


def fit_multi(M, obs, Ts, K=None):
    """M ~ B + sum_e H_e,b T_e with 10 log10 H_e = Legendre degree K; relative residuals.
    B[m,b] = b_b (BG=const) or b_b * g_m (BG=rank1). Returns (energy per template, cost).
    K defaults to the module's DEG at call time (round 23 sets DEG / BG per worker)."""
    K = DEG if K is None else K
    Mo = M[obs]; n = len(Mo)
    Tn = [T[obs] / max(T[obs].max(), 1e-300) for T in Ts]
    k1 = K + 1
    nb = NB + (n if BG == "rank1" else 0)
    quiet = sum(T.sum(1) for T in Tn) if Tn else np.zeros(n)
    q = quiet <= np.quantile(quiet, 0.3)
    b0 = 10 * np.log10(np.median(Mo[q] if q.sum() >= 2 else Mo, 0))
    exc = np.clip(Mo - 10 ** (b0 / 10), 0, None).sum()
    g0 = [10 * np.log10(max(exc / len(Tn), 1e-300) / max(T.sum(), 1e-300)) for T in Tn]
    xb = np.r_[b0, np.zeros(n)] if BG == "rank1" else b0
    x0 = np.r_[xb, np.concatenate([np.r_[g, np.zeros(K)] for g in g0])] if Tn else xb

    def model(x):
        if BG == "rank1":
            P = 10 ** ((x[NB:nb][:, None] + x[:NB][None]) / 10)
        else:
            P = np.broadcast_to(10 ** (x[:NB] / 10), Mo.shape).copy()
        for e, T in enumerate(Tn):
            P = P + 10 ** ((x[nb + e * k1:nb + (e + 1) * k1] @ LEG[:k1]) / 10)[None] * T
        return P

    fun = lambda x: ((model(x) - Mo) / Mo).ravel()
    try:
        r = least_squares(fun, x0, method="trf", max_nfev=300)
    except (np.linalg.LinAlgError, ValueError):
        # Round 23: rare non-convergence with BG=rank1 (seen once in ~2,400 windows). Only this error
        # path is new, so earlier rounds' features are unchanged.
        try:
            r = least_squares(fun, x0, method="lm", max_nfev=300 * len(x0))
        except (np.linalg.LinAlgError, ValueError):
            from types import SimpleNamespace
            f0 = np.nan_to_num(fun(x0), nan=1e6, posinf=1e6, neginf=-1e6)
            r = SimpleNamespace(x=x0, cost=0.5 * float(f0 @ f0))
    # Energies are in M units: templates are normalised and the fitted gain absorbs the scale.
    E = [float((10 ** ((r.x[nb + e * k1:nb + (e + 1) * k1] @ LEG[:k1]) / 10)[None] * T).sum()) for e, T in enumerate(Tn)]
    return E, float(r.cost)


def analyse(W, lib, trace=None):
    """trace (dict, optional) receives events, chosen templates and every labeling's fit (diagnostics)."""
    obs = np.isfinite(W).all(1)
    M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
    tot = M[obs].sum()
    ev, _, _ = matcher_v3.analyse(W, lib)
    ev = sorted(ev, key=lambda e: -e["energy"])[:MAX_EV]
    _, cost_base = fit_multi(M, obs, [])
    if not ev:
        if trace is not None:
            trace.update(ev=[], tmpl=[], res=[], tot=tot)
        return dict(share=0.0, cost=cost_base, cost0=cost_base, share_allv=0.0, cost_allv=cost_base,
                    n_ev=0, n_v=0, share_top=0.0, margin_top=0.0, cost_base=cost_base)
    # Step 2: best template per event and kind (ranking ignores the other events; refined jointly below).
    best = []
    for e in ev:
        per_kind = {}
        kinds = ((("v", e["cand_v_clip"][:KCV]), ("d", e["cand_bg_clip"][:KCB])) if CAND == "clip"
                 else (("v", e["cand_v"][:KC]), ("d", e["cand_bg"][:KC])))
        if D_ALL:
            kinds = (kinds[0], ("d", [int(c) for c in np.unique(lib.clip[lib.is_bg])]))
        for kind, cands in kinds:
            pool, sc = [], []
            for c in cands:
                P, m0 = placements(lib.clips[c].astype(float), e["minute"])
                if not len(P):
                    continue
                s = rank_grid(M, obs, P, m0)
                j = np.argsort(s)[:TOP]
                pool.extend(to_full(P[i], m0[i]) for i in j); sc.extend(s[j])
            if pool:
                per_kind[kind] = [pool[j] for j in np.argsort(sc)[:TOP]]
        best.append(per_kind)
    # Refine: per event and kind pick the placement with the lowest single-template deg-K fit cost.
    tmpl = []
    for per_kind in best:
        d = {}
        for kind, pool in per_kind.items():
            costs = [fit_multi(M, obs, [T])[1] for T in pool]
            d[kind] = pool[int(np.argmin(costs))]
        tmpl.append(d)
    # Step 3: enumerate labelings (kind per event; an event with only one kind available keeps it).
    opts = [[k for k in ("v", "d") if k in d] for d in tmpl]
    res = []
    for lab in itertools.product(*opts):
        Ts = [tmpl[i][k] for i, k in enumerate(lab)]
        E, cost = fit_multi(M, obs, Ts)
        sv = sum(x for x, k in zip(E, lab) if k == "v") / tot
        res.append((cost, sv, lab, E))
    res.sort(key=lambda r: r[0])
    if trace is not None:
        trace.update(ev=ev, tmpl=tmpl, res=res, tot=tot)
    cost, sv, lab, E = res[0]
    no_v = [r for r in res if "v" not in r[2]]
    all_v = [r for r in res if all(k == "v" for k in r[2])]
    cost0 = no_v[0][0] if no_v else cost_base
    # Top event: flip its label against the best labeling.
    alt = [r for r in res if r[2][0] != lab[0] and r[2][1:] == lab[1:]]
    return dict(share=float(sv), cost=cost, cost0=cost0, share_allv=float(all_v[0][1]) if all_v else 0.0,
                cost_allv=all_v[0][0] if all_v else cost_base, n_ev=len(ev), n_v=int(sum(k == "v" for k in lab)),
                share_top=float(E[0] / tot), margin_top=float(alt[0][0] - cost) if alt else 0.0, cost_base=cost_base)


def features(W, lib):
    r = analyse(W, lib)
    return [r["share"], np.log1p(r["cost"]), np.log1p(r["cost0"]), np.log1p(r["cost0"]) - np.log1p(r["cost"]),
            r["share_allv"], np.log1p(r["cost_allv"]), r["n_ev"], r["n_v"], r["share_top"],
            np.sign(r["margin_top"]) * np.log1p(abs(r["margin_top"])), np.log1p(r["cost_base"])]


# Round 22: labeling-rule features from the same per-labeling fits (no extra search).
# Offline (round22_label_rules.json): soft weighting of labelings with <= 1 vessel event cuts raw
# x4 RMSE on m19 0.101 -> 0.074, uncapped soft 0.099 -> 0.089 on m19_alt; neither wins on both,
# so the model gets several and learns which to trust.
X5_NAMES = ["x5_maxv1", "x5_soft02", "x5_soft05", "x5_softall02", "x5_softall05", "x5_pv02", "x5_pvall02"]


def label_features(res):
    if not res:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    out = []
    one = [r for r in res if list(r[2]).count("v") <= 1] or res

    def soft(rs, t, what="share"):
        c = np.array([r[0] for r in rs]); w = np.exp(-(c - c.min()) / (t * max(c.min(), 1e-300)))
        v = np.array([r[1] if what == "share" else float("v" in r[2]) for r in rs])
        return float((w * v).sum() / w.sum())
    out.append(float(min(one, key=lambda r: r[0])[1]))
    out += [soft(one, 0.02), soft(one, 0.05), soft(res, 0.02), soft(res, 0.05),
            soft(one, 0.02, "pv"), soft(res, 0.02, "pv")]
    return out


def features5(W, lib):
    """(x5 features, compact per-labeling fits [(cost, share, labels)]) for one window."""
    tr = {}
    analyse(W, lib, tr)
    res = [(float(r[0]), float(r[1]), "".join(r[2])) for r in tr["res"]]
    return label_features(res), res
