"""Matcher v3: joint 2-minute excerpt fit with background from uncovered minutes
and sequential subtraction of fitted events.

Construction being inverted (reports/test_eda.md, round 6): each addition is a
2-minute excerpt (60 x 2 s segments) of a VTUAD clip placed at a 2 s offset, so
it fills one minute completely and splits the other 30 segments between the
neighbouring minutes (a before, 30 - a after), possibly time-reversed, times a
gain and a smooth channel. For each event:
  1. background B = per-band median over observed minutes not yet covered;
  2. peak minute k of the residual (1-4 kHz); its excess over B is matched
     against every 1-minute library entry (offset + tilt fit);
  3. the top candidates of each source kind are refined jointly over minutes
     k-1, k, k+1: phase a, direction, and a gain correction, by the dB error
     of B + V against the residual over all 25 bands;
  4. the best candidate's V is subtracted from the residual; repeat.
Per event it reports the best fit overall and within each kind (vessel /
background recording), with their joint errors and energies.
"""
from __future__ import annotations

import numpy as np

from src import config as C
from src.models import round9_match as r9

HB = r9.HB
X_LOG = r9.X_LOG
# Round 19: channel model for clip matching = polynomial in log f of this degree (1 = offset + tilt,
# the original v3). Lowered per event so that each fit keeps >= 5 bands per parameter.
CHAN_DEG = int(__import__("os").environ.get("V3_CHAN_DEG", "1"))
SUFFIX = "" if CHAN_DEG == 1 else f"_d{CHAN_DEG}"      # cache-name suffix for non-default channels
POW = np.stack([X_LOG ** k for k in range(8)], 1)          # (25, 8)


def _deg(w):
    return int(max(1, min(CHAN_DEG, w.sum() // 5 - 1)))
K_PER_KIND = 8
MAX_EVENTS = 5
MIN_CONTRAST_DB = 2.0
MIN_SNR_DB = 2.0
MIN_BANDS = 8
GAIN_GRID = np.arange(-3.0, 3.01, 0.5)


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def _background(R, obs, covered):
    free = obs & ~covered
    rows = R[free] if free.sum() >= 4 else R[obs]
    q = 50 if free.sum() >= 4 else 25
    return np.maximum(np.percentile(rows, q, axis=0), 1e-30)


def _candidates(lib, e_db, w):
    D = e_db[w][None, :] - lib.L[:, w]
    A = POW[w][:, :_deg(w) + 1]
    coef, *_ = np.linalg.lstsq(A, D.T, rcond=None)
    rms = np.sqrt(((D - (A @ coef).T) ** 2).mean(1))
    out = []
    for kind_mask in (~lib.is_bg, lib.is_bg):
        idx = np.flatnonzero(kind_mask)
        top = idx[np.argsort(rms[idx])[:K_PER_KIND]]
        out.extend(int(j) for j in top)
    return out, coef, rms


def _per_clip(lib, rms, bg, n=40):
    """Top-n clips of one kind by their best entry's rms (distinct clips, best first)."""
    if not hasattr(lib, "v_ids"):
        lib.bg_ids = np.unique(lib.clip[lib.is_bg])
        lib.v_ids = np.unique(lib.clip[~lib.is_bg])
    ids = lib.bg_ids if bg else lib.v_ids
    per = np.full(lib.clip.max() + 1, np.inf)
    np.minimum.at(per, lib.clip, rms)
    return [int(c) for c in ids[np.argsort(per[ids])[:n]]]


def _fit_candidate(lib, j, coef_j, k, R_db, B, obs, covered, w=None):
    """Joint fit over k-1, k, k+1 for library entry j. Returns (err, V (15,25), minutes)."""
    c, s = int(lib.clip[j]), int(lib.pos[j])
    seg = lib.clips[c]
    full = seg[s:s + 30].mean(0)
    base_g = POW[:, :len(coef_j)] @ coef_j
    if w is not None and len(coef_j) > 2:
        # Higher-degree channels are only trusted over the fitted bands; hold the edge values outside.
        idx = np.flatnonzero(w)
        base_g[:idx[0]] = base_g[idx[0]]; base_g[idx[-1] + 1:] = base_g[idx[-1]]
    n = C.N_MINUTES
    use_prev = k - 1 >= 0 and obs[k - 1] and not covered[k - 1]
    use_next = k + 1 < n and obs[k + 1] and not covered[k + 1]
    G = 10 ** ((base_g[None, :] + GAIN_GRID[:, None]) / 10)               # (ng, 25)
    err_k = np.mean((_db(B + G * full) - R_db[k]) ** 2, 1)                 # (ng,)
    a_idx = np.arange(31)
    best = None
    for rev in (False, True):
        # Segments adjacent to the full minute on each side, nearest first.
        before = seg[max(0, s - 30):s][::-1]                    # clip time just before
        after = seg[s + 30:s + 60]                              # clip time just after
        prev_pool, next_pool = (after, before) if rev else (before, after)
        cp = np.r_[np.zeros((1, 25)), np.cumsum(prev_pool, 0)] / 30.0
        cn = np.r_[np.zeros((1, 25)), np.cumsum(next_pool, 0)] / 30.0
        Pp = cp[np.minimum(a_idx, len(cp) - 1)]                            # (31, 25): a segs before
        Pn = cn[np.minimum(30 - a_idx, len(cn) - 1)]                       # (31, 25): 30-a segs after
        # Phase a: a segments in minute k-1 and 30 - a in k+1 (a 2-minute excerpt).
        tot = np.repeat(err_k[:, None], 31, 1)
        if use_prev:
            tot = tot + np.mean((_db(B + G[:, None, :] * Pp[None]) - R_db[k - 1]) ** 2, 2)
        if use_next:
            tot = tot + np.mean((_db(B + G[:, None, :] * Pn[None]) - R_db[k + 1]) ** 2, 2)
        gi, a = np.unravel_index(int(np.argmin(tot)), tot.shape)
        if best is None or tot[gi, a] < best[0]:
            V = np.zeros((n, 25))
            V[k] = G[gi] * full
            mins = [k]
            if k - 1 >= 0 and obs[k - 1] and not covered[k - 1]:
                V[k - 1] = G[gi] * Pp[a]; mins.append(k - 1)
            if k + 1 < n and obs[k + 1] and not covered[k + 1]:
                V[k + 1] = G[gi] * Pn[a]; mins.append(k + 1)
            best = (float(tot[gi, a]), V, mins)
    n_used = 1 + use_prev + use_next
    return best[0] / n_used, best[1], best[2]


def _extra(lib, rms, coef, E, B, w, R, k, obs, covered, jv, jg):
    """Round 16 attribution evidence for one event (src/models/event_attr.py)."""
    if not hasattr(lib, "bg_ids"):
        lib.bg_ids = np.unique(lib.clip[lib.is_bg])
        lib.v_ids = np.unique(lib.clip[~lib.is_bg])
    per_clip = np.full(lib.clip.max() + 1, np.inf)
    np.minimum.at(per_clip, lib.clip, rms)
    v_sorted = np.sort(per_clip[lib.v_ids])
    e_db = _db(E)
    shape = np.where(w, e_db - e_db[w].mean(), np.nan)
    hb_ex = lambda m: float(np.clip(R[m, HB] - B[HB], 0, None).sum()) if 0 <= m < C.N_MINUTES and obs[m] and not covered[m] else np.nan
    ek = max(hb_ex(k), 1e-30)
    return dict(rms_bg_rec=per_clip[lib.bg_ids].copy(), rms_v_top=v_sorted[:5].copy(), rms_v_q10=float(v_sorted[min(9, len(v_sorted) - 1)]),
                ex_shape=shape, tilt_v=float(coef[1, jv]), tilt_bg=float(coef[1, jg]),
                prev_ratio=hb_ex(k - 1) / ek, next_ratio=hb_ex(k + 1) / ek, n_bands_w=int(w.sum()))


def analyse(W, lib, with_extra=False):
    obs = np.isfinite(W).all(1)
    M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
    R = M.copy()
    covered = np.zeros(C.N_MINUTES, bool)
    events = []
    for _ in range(MAX_EVENTS):
        B = _background(R, obs, covered)
        hb = np.where(obs & ~covered, R[:, HB].sum(1), -1.0)
        k = int(np.argmax(hb))
        if hb[k] <= 0 or _db(hb[k]) - _db(B[HB].sum()) < MIN_CONTRAST_DB:
            break
        E = np.maximum(R[k] - B, 1e-30)
        w = _db(E) - _db(B) >= MIN_SNR_DB
        if w.sum() < MIN_BANDS:
            break
        cands, coef, rms = _candidates(lib, _db(E), w)
        R_db = _db(R)
        fits = {}
        for j in cands:
            fits[j] = _fit_candidate(lib, j, coef[:_deg(w) + 1, j], k, R_db, B, obs, covered, w)
        order = sorted(fits, key=lambda j: fits[j][0])
        jb = order[0]
        jv = min((j for j in fits if not lib.is_bg[j]), key=lambda j: fits[j][0])
        jg = min((j for j in fits if lib.is_bg[j]), key=lambda j: fits[j][0])
        err, V, mins = fits[jb]
        extra = _extra(lib, rms, coef, E, B, w, R, k, obs, covered, jv, jg) if with_extra else {}
        events.append(dict(minute=k, clip=int(lib.clip[jb]), kind="background" if lib.is_bg[jb] else "vessel",
                           err=float(err), err_vessel=float(fits[jv][0]), err_bg=float(fits[jg][0]),
                           peak_rms=float(rms[jb]), energy=float(V.sum()),
                           energy_vessel=float(fits[jv][1].sum()), energy_bg=float(fits[jg][1].sum()),
                           clip_vessel=int(lib.clip[jv]), n_minutes=len(mins), mins=mins,
                           # Round 21: candidate clips per kind, best joint fit first (used by exact_v4).
                           cand_v=list(dict.fromkeys(int(lib.clip[j]) for j in order if not lib.is_bg[j])),
                           cand_bg=list(dict.fromkeys(int(lib.clip[j]) for j in order if lib.is_bg[j])),
                           # Round 22: per-clip ranking (best entry per clip on the peak-minute fit).
                           cand_v_clip=_per_clip(lib, rms, False), cand_bg_clip=_per_clip(lib, rms, True),
                           V_vessel=fits[jv][1], V_bg=fits[jg][1],
                           peak_snr_db=float(_db(E[w].sum()) - _db(B[w].sum())), **extra))
        R = np.maximum(R - V, 1e-30 * obs[:, None])
        covered[mins] = True
    B = _background(R, obs, np.zeros(C.N_MINUTES, bool))
    resid_excess = float(np.clip(R - B[None, :], 0, None)[obs].sum())
    return events, float(M.sum()), resid_excess


FEATURE_NAMES = ["v3_n_events", "v3_n_vessel", "v3_n_bg", "v3_share_vessel", "v3_share_bg", "v3_share_all",
                 "v3_share_vessel_any", "v3_soft_share", "v3_margin_top", "v3_err_top", "v3_peakrms_top", "v3_snr_top",
                 "v3_err_vessel_min", "v3_err_bg_min", "v3_resid_excess", "v3_minutes", "v3_share_vessel_good"]


def features(W, lib):
    ev, M, resid = analyse(W, lib)
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    f.update(v3_err_top=9.0, v3_peakrms_top=3.0, v3_err_vessel_min=9.0, v3_err_bg_min=9.0, v3_resid_excess=resid / M)
    if not ev:
        return [f[k] for k in FEATURE_NAMES]
    for e in ev:
        mv, mb = np.sqrt(e["err_vessel"]), np.sqrt(e["err_bg"])
        is_v = mv <= mb
        f["v3_n_vessel" if is_v else "v3_n_bg"] += 1
        f["v3_share_vessel" if is_v else "v3_share_bg"] += (e["energy_vessel"] if is_v else e["energy_bg"]) / M
        f["v3_share_all"] += e["energy"] / M
        f["v3_share_vessel_any"] += e["energy_vessel"] / M
        f["v3_soft_share"] += e["energy_vessel"] / M / (1 + np.exp(-(mb - mv) / 0.15))
        if is_v and e["peak_rms"] <= 1.2:
            f["v3_share_vessel_good"] += e["energy_vessel"] / M
        f["v3_err_vessel_min"] = min(f["v3_err_vessel_min"], mv)
        f["v3_err_bg_min"] = min(f["v3_err_bg_min"], mb)
        f["v3_minutes"] += e["n_minutes"]
    top = max(ev, key=lambda e: e["energy"])
    f.update(v3_n_events=len(ev), v3_margin_top=np.sqrt(top["err_bg"]) - np.sqrt(top["err_vessel"]),
             v3_err_top=np.sqrt(top["err"]), v3_peakrms_top=top["peak_rms"], v3_snr_top=top["peak_snr_db"])
    return [f[k] for k in FEATURE_NAMES]


def soft_vessel_share(events, M_total, tau=0.5):
    s = 0.0
    for e in events:
        w_v = 1 / (1 + np.exp(-(e["err_bg"] - e["err_vessel"]) / tau))
        s += w_v * e["energy_vessel"]
    return min(s / M_total, 1.0)
