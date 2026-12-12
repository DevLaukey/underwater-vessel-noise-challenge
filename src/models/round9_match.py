"""Round 9: reconstruct the added passage reference by matching VTUAD excerpts.

The organisers' additions derive from the public VTUAD v1.3.2 clips. An
excerpt placed on the minute grid fully covers at least one minute, whose
spectrum is then the mean of 30 consecutive 2 s segments of the clip times a
gain and a smooth relative channel. For each burst in a window:
  1. take the peak minute's excess over the per-band floor;
  2. find the library entry (every 1-minute sliding mean of every clip) whose
     dB spectrum best matches it after fitting offset + tilt (channel);
  3. extend into neighbouring minutes by choosing how many clip segments fall
     in each (forward or time-reversed), stopping at a partial minute;
  4. repeat on the remaining minutes (up to MAX_BURSTS).
The reconstructed added energy covers all bands, including bands where the
addition is below the background. share = added / mixture over observed
cells. Windows with no accepted match get share 0.

This is inference against a permitted public corpus; no parameter is fitted
on test inputs. Thresholds are chosen on constructed windows only.

Run: python -m src.models.round9_match eval   (constructed sets, known labels)
     python -m src.models.round9_match test   (writes submissions/submission_round9.csv)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config as C
from src.data import io
from src.evaluation import metrics
from src.inference import submission
from src.synth import dataset

OUT = C.ARTIFACTS / "round9"
X_LOG = np.log10(C.BAND_CENTRES_HZ / 1000.0)
HB = (C.BAND_CENTRES_HZ >= 1000) & (C.BAND_CENTRES_HZ <= 4000)
MAX_BURSTS = 3
MIN_SNR_DB = 3.0       # bands used for matching: excess at least this far above floor
MIN_BANDS = 10
TAU_DB = 1.0           # accept a match when its residual RMS is at most this
MIN_CONTRAST_DB = 3.0  # broadband 1-4 kHz excess needed to look for a burst


class Library:
    def __init__(self):
        clips, cmeta = dataset.load_segments()
        self.clips, self.cmeta = clips, cmeta
        L, cl, pos = [], [], []
        for c, s in enumerate(clips):
            if len(s) < 30:
                continue
            cs = np.cumsum(np.r_[np.zeros((1, s.shape[1])), s], 0)
            m = (cs[30:] - cs[:-30]) / 30.0
            L.append(10 * np.log10(m)); cl.append(np.full(len(m), c)); pos.append(np.arange(len(m)))
        self.L, self.clip, self.pos = np.concatenate(L), np.concatenate(cl), np.concatenate(pos)
        self.is_bg = cmeta["kind"].to_numpy()[self.clip] == "background"
        self.last = {}

    def match(self, e_db, w):
        D = e_db[w][None, :] - self.L[:, w]
        A = np.c_[np.ones(w.sum()), X_LOG[w]]
        coef, *_ = np.linalg.lstsq(A, D.T, rcond=None)
        R = D - (A @ coef).T
        rms = np.sqrt((R ** 2).mean(1))
        j = int(np.argmin(rms))
        g_db = coef[0, j] + coef[1, j] * X_LOG          # channel + gain on all 25 bands
        # Best fit within each source kind (vessel passages vs background recordings).
        jv = int(np.flatnonzero(~self.is_bg)[np.argmin(rms[~self.is_bg])])
        jb = int(np.flatnonzero(self.is_bg)[np.argmin(rms[self.is_bg])])
        peak_e = lambda i: float((10 ** ((coef[0, i] + coef[1, i] * X_LOG + self.L[i]) / 10)).sum())
        self.last = dict(rms_vessel=float(rms[jv]), rms_bg=float(rms[jb]),
                         tilt=float(coef[1, j]), offset=float(coef[0, j]), n_bands=int(w.sum()),
                         peak_energy=peak_e(j), peak_energy_vessel=peak_e(jv), peak_energy_bg=peak_e(jb))
        return rms[j], int(self.clip[j]), int(self.pos[j]), g_db


def _fit_partial(M_db, floor, G, segs):
    """Best number of segments (0..len(segs)) taken from the END of `segs` for one minute."""
    if not np.isfinite(M_db).all():
        return 0, None
    best, best_err, best_v = 0, np.inf, np.zeros(C.N_BANDS)
    cum = np.cumsum(segs[::-1], 0)                      # cum[a-1] = sum of last a segments
    for a in range(0, len(segs) + 1):
        v = G * (cum[a - 1] / 30.0) if a else np.zeros(C.N_BANDS)
        err = np.mean((10 * np.log10(floor + v) - M_db) ** 2)
        if err < best_err:
            best, best_err, best_v = a, err, v
    return best, best_v


def reconstruct(X, lib, tau=TAU_DB, return_info=False, floor_q=None, max_bursts=MAX_BURSTS,
                min_contrast=MIN_CONTRAST_DB, min_bands=MIN_BANDS):
    """X (15, 25) dB with NaN minutes -> added energy V (15, 25) linear, info."""
    obs = np.isfinite(X).all(1)
    M = np.where(obs[:, None], 10 ** (np.nan_to_num(X) / 10), 0.0)
    floor = 10 ** ((np.nanmedian(X, 0) if floor_q is None else np.nanpercentile(X, floor_q, axis=0)) / 10)
    V = np.zeros_like(M)
    used = np.zeros(C.N_MINUTES, bool) | ~obs
    info = []
    for _ in range(max_bursts):
        bb = np.where(used, -np.inf, 10 * np.log10(M[:, HB].sum(1) + 1e-30))
        k = int(np.argmax(bb))
        if not np.isfinite(bb[k]) or bb[k] - 10 * np.log10(floor[HB].sum()) < min_contrast:
            break
        E = np.maximum(M[k] - floor, 1e-30)
        snr = 10 * np.log10(E / floor)
        w = snr >= MIN_SNR_DB
        if w.sum() < min_bands:
            break
        rms, c, s, g_db = lib.match(10 * np.log10(E), w)
        if rms > tau:
            break
        G = 10 ** (g_db / 10)
        seg = lib.clips[c]
        V[k] = G * seg[s:s + 30].mean(0)
        used[k] = True
        # Extend both ways, trying forward and time-reversed placement of the clip.
        best = None
        for rev in (False, True):
            Vt, tot_err, marks = np.zeros_like(M), 0.0, []
            for step in (-1, 1):
                # Segments available beyond the full minute on this side.
                if (step == -1) != rev:
                    pool = seg[:s]                       # earlier clip time
                else:
                    pool = seg[s + 30:][::-1]            # later clip time, nearest last
                m = k + step
                while 0 <= m < C.N_MINUTES and len(pool) and not used[m]:
                    a, v = _fit_partial(np.log10(M[m] + 1e-30) * 10 if obs[m] else np.full(25, np.nan),
                                        floor, G, pool[-30:] if len(pool) >= 30 else pool)
                    if v is None or a == 0:
                        break
                    Vt[m] = v; marks.append(m)
                    tot_err += np.mean((10 * np.log10(floor + v) - 10 * np.log10(M[m])) ** 2)
                    if a < min(30, len(pool)):
                        break
                    pool = pool[:-30]
                    m += step
            if best is None or tot_err < best[0]:
                best = (tot_err, Vt, marks)
        V += best[1]
        used[best[2]] = True
        e_energy = float(G @ seg[s:s + 30].mean(0) + best[1].sum())
        # Energy of the event under each source hypothesis (span ratio from the best fit).
        span_ratio = e_energy / max(float(G @ seg[s:s + 30].mean(0)), 1e-30)
        lib.last["energy_vessel"] = lib.last["peak_energy_vessel"] * span_ratio
        lib.last["energy_bg"] = lib.last["peak_energy_bg"] * span_ratio
        info.append(dict(minute=k, clip=c, pos=s, rms=float(rms), n_extra=len(best[2]),
                         first=min([k] + best[2]), last=max([k] + best[2]), energy=e_energy,
                         peak_snr_db=float(10 * np.log10(E[w].sum() / floor[w].sum())), **lib.last))
    V = np.minimum(V, M)
    return (V, info) if return_info else V


def share_of(X, V):
    obs = np.isfinite(X).all(1)
    M = np.where(obs[:, None], 10 ** (np.nan_to_num(X) / 10), 0.0)
    return float(V.sum() / M.sum())


def predict(Xs, lib, tau=TAU_DB):
    sh, nb, rms = np.zeros(len(Xs)), np.zeros(len(Xs), int), np.full(len(Xs), np.nan)
    for i, X in enumerate(Xs):
        V, info = reconstruct(X, lib, tau, return_info=True)
        sh[i], nb[i] = share_of(X, V), len(info)
        if info:
            rms[i] = min(d["rms"] for d in info)
    return sh, nb, rms


def baseline_share(X):
    """Submitted LightGBM (trained on bgaug only), used as the fallback for unmatched windows."""
    import json
    import lightgbm as lgb
    from src.features import acoustic
    cfg = json.loads((C.ARTIFACTS / "baseline" / "config.json").read_text())
    F, names = acoustic.compute(X)
    b = lgb.Booster(model_file=str(C.ARTIFACTS / "baseline" / "share_lgb.txt"))
    return np.clip(b.predict(F[:, [names.index(n) for n in cfg["feature_names"]]]), 0, 1)


def evaluate(n=2000):
    lib = Library()
    rows = []
    for variant, per in [("m3_base", 6000), ("m7_bedlow50", 3000)]:
        d = dataset.load(variant, per)
        diag = np.flatnonzero(d["bg_fold"] == d["clip_fold"])
        sel = np.random.default_rng(0).choice(diag, min(n, len(diag)), replace=False)
        X, y, pres = d["X"][sel].astype(float), d["y"][sel], d["present"][sel]
        fb = baseline_share(X)
        rep = metrics.regression_report(y, fb)
        print(f"{variant:12s} model only           rmse {rep['rmse']:.4f}", flush=True)
        for tau in (0.8, 1.0, 1.3, 1.6):
            p, nb, _ = predict(X, lib, tau)
            for kind, q in [("match", p), ("hybrid", np.where(nb > 0, p, fb))]:
                rep = metrics.regression_report(y, q)
                rows.append(dict(set=variant, tau=tau, kind=kind, **rep, auc=metrics.auc(pres, q),
                                 matched=float((nb > 0).mean()), matched_absent=float((nb[~pres] > 0).mean())))
                print(f"{variant:12s} tau {tau:.1f} {kind:6s} rmse {rep['rmse']:.4f} bias {rep['bias']:+.3f} "
                      f"auc {rows[-1]['auc']:.3f} matched {rows[-1]['matched']:.2f} "
                      f"(absent {rows[-1]['matched_absent']:.2f})", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round9_match_eval.csv", index=False)
    return tab


def test(tau=TAU_DB):
    lib = Library()
    t = io.load_test()
    X = io.table_to_cube(t)
    p, nb, rms = predict(X, lib, tau)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "test_match.npz", share=p, n_bursts=nb, rms=rms)
    # Evidence score: matched windows by match quality; unmatched windows low.
    score = np.where(nb > 0, 1.0 - np.clip(np.nan_to_num(rms, nan=tau) / (2 * tau), 0, 0.5), 0.1 * np.clip(p, 0, 1))
    out = C.SUBMISSIONS / "submission_round9.csv"
    checks = submission.write(submission.build(t[C.ID_COL], p, score), out, out.with_suffix(".validation.json"))
    print("written", out, "checks", checks.get("all_passed"), "matched windows", float((nb > 0).mean()),
          "mean share", round(float(p.mean()), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["eval", "test"])
    ap.add_argument("--tau", type=float, default=TAU_DB)
    a = ap.parse_args()
    for s in a.steps:
        {"eval": evaluate, "test": lambda: test(a.tau)}[s]()
