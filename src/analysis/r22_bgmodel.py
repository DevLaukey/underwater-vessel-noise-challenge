"""Round 22e: with the TRUE excerpt templates given (vessel Tv, distractor Td), how accurate is the
vessel share under different background models? Isolates the energy-fit model from search/labeling.
  const   B[m,b] = b_b                       (exact_v4.fit_multi, round 21)
  rank1   B[m,b] = b_b * g_m                  (per-minute overall level)
  rank2   B[m,b] = b_b * g_m + c_b * h_m
Channel: Legendre degree K per template (10 log10 H). Relative residuals.
Usage: python -m src.analysis.r22_bgmodel [variant] [n] [jobs]"""
import json, sys
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import least_squares
from src import config as C
from src.models import exact_v4
from src.synth import dataset, minute_sim

LEG = exact_v4.LEG; NB = C.N_BANDS


def fit(M, obs, Ts, bg="const", K=2):
    Mo = M[obs]; n = len(Mo)
    Tn = [T[obs] / max(T[obs].max(), 1e-300) for T in Ts]
    k1 = K + 1
    nb = {"const": NB, "rank1": NB + n, "rank2": 2 * NB + 2 * n}[bg]
    quiet = sum(T.sum(1) for T in Tn) if Tn else np.zeros(n)
    q = quiet <= np.quantile(quiet, 0.3)
    b0 = 10 * np.log10(np.median(Mo[q] if q.sum() >= 2 else Mo, 0))
    exc = np.clip(Mo - 10 ** (b0 / 10), 0, None).sum()
    g0 = [10 * np.log10(max(exc / max(len(Tn), 1), 1e-300) / max(T.sum(), 1e-300)) for T in Tn]
    xb = {"const": b0, "rank1": np.r_[b0, np.zeros(n)], "rank2": np.r_[b0, b0 - 10, np.zeros(n), np.zeros(n)]}[bg]
    x0 = np.r_[xb, np.concatenate([np.r_[g, np.zeros(K)] for g in g0])] if Tn else xb

    def bgm(x):
        if bg == "const":
            return np.broadcast_to(10 ** (x[:NB] / 10), Mo.shape)
        if bg == "rank1":
            return 10 ** ((x[NB:NB + n][:, None] + x[:NB][None]) / 10)
        return 10 ** ((x[2 * NB:2 * NB + n][:, None] + x[:NB][None]) / 10) + 10 ** ((x[2 * NB + n:2 * NB + 2 * n][:, None] + x[NB:2 * NB][None]) / 10)

    def parts(x):
        return [10 ** ((x[nb + e * k1:nb + (e + 1) * k1] @ LEG[:k1]) / 10)[None] * T for e, T in enumerate(Tn)]

    def model(x):
        return bgm(x) + sum(parts(x)) if Tn else bgm(x)
    r = least_squares(lambda x: ((model(x) - Mo) / Mo).ravel(), x0, method="trf", max_nfev=500)
    return [float(P.sum()) for P in parts(r.x)], float(r.cost)


def chunk(seed, n, variant):
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = dataset.load_sources()
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    out, tries = [], 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        p = {}
        c, dc = int(rng.choice(vpool)), int(rng.choice(dpool))
        W, y, pres, snr = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[dc], p)
        if not pres or y < 0.02:
            continue
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        tot = M[obs].sum()
        Ts = [p["Tv"]] + ([p["Td"]] if "Td" in p and p["Dc"].sum() > 0 else [])
        row = dict(y=float(y))
        for b in ("const", "rank1", "rank2"):
            for K in (2, 3):
                E, cost = fit(M, obs, Ts, b, K)
                row[f"{b}_k{K}"] = E[0] / tot
        out.append(row)
    return out


def main(variant="m19", n=96, jobs=12):
    n, jobs = int(n), int(jobs)
    import pandas as pd
    d = pd.DataFrame([r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2800 + i, n // jobs, variant) for i in range(jobs)) for r in part])
    d.to_csv(C.REPORTS / "tables" / f"round22_bgmodel_{variant}_rows.csv", index=False)
    rep = {"variant": variant, "n": len(d)}
    for col in d.columns[1:]:
        rep[col] = round(float(np.sqrt(np.mean((np.clip(d[col], 0, 1) - d.y) ** 2))), 4)
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / f"round22_bgmodel_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
