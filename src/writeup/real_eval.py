"""Evaluation on real South African measurements with station-held-out models (reports/writeup_declaration.md).

Steps:
  real    unaltered windows, label-free controls, occlusion, cases (needs only the released SA data + weights)
  inject  controlled additions on real held-out windows (also needs the VTUAD download)
Run: python -m src.writeup.real_eval real inject
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from src import config as C
from src.data import sa_windows
from src.evaluation import splits
from src.models import cnn

ART = C.ARTIFACTS / "writeup"
TAB = C.REPORTS / "tables" / "writeup"
NAMES = {1: "Richards Bay", 2: "Durban", 3: "Cape Recife", 4: "Bird Island", 5: "St Croix", 6: "Riy Banks",
         7: "St Francis", 9: "Fish Hoek", 10: "Sea Point", 13: "Saldanha Bay"}
GROUPS = {"31.5-100 Hz": (0, 6), "126-398 Hz": (6, 12), "501-1585 Hz": (12, 18), "2-7.9 kHz": (18, 25)}
N_INJ, SEED, NB = 2000, C.SEED + 5101, 1000


def load_models():
    out = []
    for k in range(splits.N_FOLDS):
        ck = torch.load(ART / f"w96e10x_fold{k}_f16.pt", weights_only=False, map_location="cpu")
        m = cnn.CNNModel(**ck["params"])
        m.net = cnn.Net(m.width, 4)
        m.net.load_state_dict({a: v.float() if v.is_floating_point() else v for a, v in ck["state"].items()})
        m.net.to(cnn.DEV)
        out.append(m)
    return out


def predict(models, X, fold):
    p = np.full(len(X), np.nan)
    for k, m in enumerate(models):
        s = fold == k
        if s.any():
            p[s] = m.predict(X[s].astype(np.float64))
    return p


def level_db(X):
    """Mean over observed minutes of the 25-band energy sum, dB (source-export convention, uncalibrated)."""
    E = 10 ** (np.asarray(X, float) / 10)
    tot = np.where(np.isfinite(X).all(2), np.nansum(E, 2), np.nan)
    return 10 * np.log10(np.nanmean(tot, 1))


def excess_floor(X, q=25):
    """Energy share above the per-band q-th percentile over minutes: the simple acoustic baseline."""
    E = 10 ** (np.asarray(X, float) / 10)
    f = np.nanpercentile(E, q, axis=1)[:, None, :]
    return np.nansum(np.clip(E - f, 0, None), (1, 2)) / np.nansum(E, (1, 2))


def day_boot(df, stat, rng, n=NB):
    """Bootstrap over recording days of one station. stat maps a row-index array to a number."""
    inv = pd.factorize(df["day"])[0]
    rows = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    b = [stat(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])) for _ in range(n)]
    return np.nanpercentile(b, [2.5, 97.5])


def occlude(X, g):
    """Set a band group to its own window floor (20th percentile over minutes)."""
    Z = np.array(X, float)
    a, b = GROUPS[g]
    f = np.nanpercentile(Z[:, :, a:b], 20, axis=1)[:, None, :]
    Z[:, :, a:b] = np.where(np.isfinite(Z[:, :, a:b]), np.broadcast_to(f, Z[:, :, a:b].shape), np.nan)
    return Z


def real(models):
    X, meta = sa_windows.load_bank()
    meta = meta.copy()
    fold = splits.site_fold(meta["site_id"])
    rng = np.random.default_rng(SEED)
    meta["day"] = meta["start"].dt.floor("D"); meta["fold"] = fold
    meta["index"] = predict(models, X, fold)
    meta["level_db"] = level_db(X); meta["excess"] = excess_floor(X)
    meta["n_missing"] = (~np.isfinite(X).all(2)).sum(1)
    floor = meta.groupby("recorder_site")["level_db"].transform(lambda v: v.quantile(.1))
    meta["level_rel"] = meta["level_db"] - floor          # dB above the recorder's own 10th percentile
    # Control A: the same minutes in random order.
    Z = np.empty_like(X)
    for i in range(len(X)):
        Z[i] = X[i][rng.permutation(C.N_MINUTES)]
    meta["index_shuffled"] = predict(models, Z, fold)
    # Control B: keep each minute's level, remove spectral change.
    E = 10 ** (X / 10); tot = np.nansum(E, 2); tot[~np.isfinite(X).all(2)] = np.nan
    shape = np.nansum(E, 1); shape /= shape.sum(1, keepdims=True)
    Z = 10 * np.log10(tot[:, :, None] * shape[:, None, :])
    meta["index_levelonly"] = predict(models, Z, fold)
    # Control C: keep the spectrum of each minute, remove level change.
    mean = np.nanmean(tot, 1)[:, None]
    Z = X + 10 * np.log10(mean / tot)[:, :, None]
    meta["index_flatlevel"] = predict(models, Z, fold)
    for g in GROUPS:
        meta["occ_" + g] = predict(models, occlude(X, g), fold)
    meta.to_parquet(ART / "real_windows.parquet", index=False)
    rows = []
    for (sid), g in meta.groupby("site_id"):
        g = g.reset_index(drop=True); v = g["index"].to_numpy()
        lo, hi = day_boot(g, lambda i: np.median(v[i]), rng)
        lo9, hi9 = day_boot(g, lambda i: np.mean(v[i] > .2), rng)
        rho = [(len(r), spearmanr(r["index"], r["level_db"])[0], spearmanr(r["index"], r["excess"])[0])
               for _, r in g.groupby("recorder_site")]
        w = np.array([r[0] for r in rho], float)
        rows.append(dict(site_id=sid, site=NAMES[sid], fold=int(g["fold"].iloc[0]), windows=len(g), days=g["day"].nunique(),
                         recorders=g["recorder"].nunique(), start=g["start"].min().date(), end=g["start"].max().date(),
                         index_median=np.median(v), lo=lo, hi=hi, frac_gt_02=np.mean(v > .2), frac_lo=lo9, frac_hi=hi9,
                         level_rel_median=g["level_rel"].median(),
                         rho_level=np.average([r[1] for r in rho], weights=w),
                         rho_excess=np.average([r[2] for r in rho], weights=w)))
    s = pd.DataFrame(rows); s.to_csv(TAB / "real_sites.csv", index=False)
    print(s.round(3).to_string())
    hi = meta["index"] > .2
    c = []
    for k in ["index_shuffled", "index_levelonly", "index_flatlevel"] + ["occ_" + g for g in GROUPS]:
        # Equal station weight, so the largest stations do not set the result.
        per = meta.groupby("site_id")[["index", k]].mean()
        ph = meta[hi].groupby("site_id")[["index", k]].mean()
        c.append(dict(control=k, spearman=spearmanr(meta["index"], meta[k])[0], mean_before=per["index"].mean(),
                      mean_after=per[k].mean(), high_before=ph["index"].mean(), high_after=ph[k].mean(),
                      high_sites_falling=int((ph[k] < ph["index"]).sum()), high_sites=len(ph)))
    c = pd.DataFrame(c); c.to_csv(TAB / "real_controls.csv", index=False); print(c.round(3).to_string())
    # Coverage by month, for the time-resolved map.
    m = meta.assign(month=meta["start"].dt.strftime("%Y-%m"))
    m = m.groupby(["site_id", "month"]).agg(windows=("index", "size"), days=("day", "nunique"), index_median=("index", "median"),
                                            frac_gt_02=("index", lambda x: np.mean(x > .2)),
                                            level_rel=("level_rel", "median")).reset_index()
    m.to_csv(TAB / "real_months.csv", index=False)
    # Cases by rule.
    rows = []
    for sid in (1, 5, 13, 7):
        g = meta[meta["site_id"] == sid]
        for q in (.99, .5, .05):
            i = (g["index"] - g["index"].quantile(q)).abs().idxmin()
            rows.append((sid, f"p{int(q * 100)}", i))
        loud = g[g["level_rel"] >= g["level_rel"].quantile(.99)]
        rows.append((sid, "loud_low_index", loud["index"].idxmin()))
    cs = pd.DataFrame(rows, columns=["site_id", "rule", "row"]).join(
        meta[["recorder", "start", "index", "excess", "level_db", "level_rel", "n_missing"]], on="row")
    cs.to_csv(TAB / "cases.csv", index=False); print(cs.to_string())


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def inject(models):
    from src.models import round25
    from src.synth import dataset, minute_sim
    bg, meta, bfold, clips, cmeta, cfold, vessel = dataset.load_sources()
    rng = np.random.default_rng(SEED + 1)
    # The released windows keep their own missing minutes (duty-cycled stations have no complete window).
    cfg = replace(round25.VARIANTS["c25_b"], p_bg_aug=0.0, test_mask=False, p_mask_first=0.0, p_mask_last=0.0)
    vessel = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    D, Xs = [], []
    for sid in NAMES:
        pool = np.flatnonzero(meta["site_id"].to_numpy() == sid); k = splits.SITE_FOLD[sid]
        sel = rng.choice(pool, N_INJ)
        X, y, pres, snr, used = minute_sim.simulate_n(bg, sel, clips, vessel[cfold[vessel] == k], rng, cfg, dpool, None, pp := [])
        pp = np.array(pp).sum(2)                    # energy of background, uncounted, counted
        Xs.append(X)
        D.append(pd.DataFrame(dict(site_id=sid, fold=k, row=sel, day=meta["start"].dt.floor("D").to_numpy()[sel], y=y,
                                   present=pres, snr=snr, clip=used, uncounted=pp[:, 1] / pp.sum(1))))
    D, X = pd.concat(D, ignore_index=True), np.concatenate(Xs)
    fold = D["fold"].to_numpy()
    D["model"] = predict(models, X, fold)
    raw = {"level": level_db(X), "excess": excess_floor(X)}
    D["excess_raw"] = raw["excess"]
    for k in range(splits.N_FOLDS):
        tr, te = fold != k, fold == k
        D.loc[te, "constant"] = D["y"][tr].mean()
        for n, v in raw.items():
            D.loc[te, n] = IsotonicRegression(out_of_bounds="clip").fit(v[tr], D["y"][tr]).predict(v[te])
    # 90 % interval half-width from residuals of other stations, by prediction bin.
    edges = [0, .02, .05, .1, .2, .35, .5, .7, 1.0001]
    b = np.digitize(D["model"], edges) - 1; res = (D["y"] - D["model"]).abs().to_numpy()
    sid_ = D["site_id"].to_numpy(); half = np.zeros(len(D))
    for s in NAMES:
        for j in range(len(edges) - 1):
            cal, te = (sid_ != s) & (b == j), (sid_ == s) & (b == j)
            half[te] = np.quantile(res[cal], .9)
    D["half"] = half; D["covered"] = res <= half
    D.to_parquet(ART / "injected.parquet", index=False)
    pd.DataFrame([dict(lo=edges[j], hi=min(edges[j + 1], 1), n=int((b == j).sum()), mean_true=D["y"][b == j].mean(),
                       p5=D["y"][b == j].quantile(.05), p95=D["y"][b == j].quantile(.95),
                       half90=np.quantile(res[b == j], .9)) for j in range(len(edges) - 1)]).to_csv(TAB / "intervals.csv", index=False)
    M = ["constant", "level", "excess", "model"]
    rows = []
    for s, g in D.groupby("site_id"):
        g = g.reset_index(drop=True); y = g["y"].to_numpy()
        r = dict(site_id=s, site=NAMES[s], n=len(g), distinct_windows=g["row"].nunique(), days=g["day"].nunique())
        for m in M:
            r["rmse_" + m] = rmse(g[m].to_numpy(), y)
        p = g["model"].to_numpy(); e = g["excess"].to_numpy()
        r["lo"], r["hi"] = day_boot(g, lambda i: rmse(p[i], y[i]), rng)
        r["gain_lo"], r["gain_hi"] = day_boot(g, lambda i: rmse(e[i], y[i]) - rmse(p[i], y[i]), rng)
        r["bias"] = float(np.mean(p - y)); r["auc"] = roc_auc_score(g["present"], p); r["auc_excess"] = roc_auc_score(g["present"], g["excess_raw"])
        r["coverage90"] = g["covered"].mean(); rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(TAB / "injection_sites.csv", index=False); print(T.round(3).to_string())
    S = T.set_index("site_id"); pool = {}
    for c in ["rmse_" + m for m in M] + ["bias", "auc", "auc_excess", "coverage90"]:
        v = S[c].to_numpy(); bt = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
        pool[c] = [float(v.mean()), *map(float, np.percentile(bt, [2.5, 97.5]))]
    # Performance by added-to-background ratio and by uncounted share.
    rows = []
    eq = lambda g, f: float(np.mean([f(h) for _, h in g.groupby("site_id")]))  # noqa: E731
    cuts = [("no addition", ~D["present"])] + [(f"{a} to {a + 5} dB", (D["snr"] >= a) & (D["snr"] < a + 5)) for a in range(-15, 20, 5)]
    for lab, s in cuts:
        g = D[s]; rows.append(dict(stratum=lab, n=len(g), mean_true=g["y"].mean(), **{m: eq(g, lambda h, m=m: rmse(h[m], h["y"])) for m in M},
                                   bias=eq(g, lambda h: (h["model"] - h["y"]).mean())))
    for lab, s in [("uncounted = 0", D["uncounted"] <= 1e-9), ("uncounted 0-20 %", (D["uncounted"] > 1e-9) & (D["uncounted"] < .2)),
                   ("uncounted > 20 %", D["uncounted"] >= .2)]:
        g = D[s]; rows.append(dict(stratum=lab, n=len(g), mean_true=g["y"].mean(), **{m: eq(g, lambda h, m=m: rmse(h[m], h["y"])) for m in M},
                                   bias=eq(g, lambda h: (h["model"] - h["y"]).mean())))
    st = pd.DataFrame(rows); st.to_csv(TAB / "injection_strata.csv", index=False); print(st.round(3).to_string())
    # Missing minutes.
    rows = []
    for n in (0, 1, 3, 5, 8):
        Z = X.copy()
        for i in range(len(Z)):
            obs = np.flatnonzero(np.isfinite(Z[i, :, 0])); Z[i, rng.choice(obs, min(n, len(obs) - 1), replace=False)] = np.nan
        p = predict(models, Z, fold)
        rows.append(dict(removed=n, rmse=eq(D.assign(p=p), lambda h: rmse(h["p"], h["y"])),
                         median_abs_change=float(np.median(np.abs(p - D["model"])))))
    ms = pd.DataFrame(rows); ms.to_csv(TAB / "missing.csv", index=False); print(ms.round(4).to_string())
    # Occlusion on windows with an addition.
    rows = []
    for g in GROUPS:
        p = predict(models, occlude(X, g), fold); s = D["present"].to_numpy()
        rows.append(dict(group=g, rmse_all=eq(D.assign(p=p), lambda h: rmse(h["p"], h["y"])),
                         mean_change_present=float((p - D["model"].to_numpy())[s].mean())))
    oc = pd.DataFrame(rows); oc.to_csv(TAB / "occlusion_injected.csv", index=False); print(oc.round(4).to_string())
    # Equal-energy source control on the same real windows.
    cfg1 = replace(cfg, p_present=1.0, p_distract=0.0, fine_parts=(1.0, 0, 0))
    # Sources never added in training: real sound of another station, and noise with a wind-like spectrum.
    whole = np.isfinite(bg[:, :, 0]).all(1); sids = meta["site_id"].to_numpy()
    tilt = 10 ** (-0.7 * np.log10(C.BAND_CENTRES_HZ / 1000))
    wind = {i: np.repeat(tilt[None] * 10 ** (np.cumsum(rng.normal(0, 1, (8, 1)), 0) / 10), 30, 0) for i in range(200)}
    rows = []
    for s in NAMES:
        k = splits.SITE_FOLD[s]; q = np.flatnonzero(sids == s)
        other = rng.choice(np.flatnonzero(whole & (sids != s)), 300, replace=False)
        sa = {int(i): np.repeat(10 ** (bg[i] / 10), 30, 0) for i in other}
        sources = {"vessel": (clips, vessel[cfold[vessel] == k]), "background": (clips, dpool),
                   "other station": (sa, np.array(list(sa))), "wind-like noise": (wind, np.arange(200))}
        for db in (-10.0, -5.0, 0.0, 5.0, 10.0):
            c1 = replace(cfg1, snr_db_range=(db, db)); sel = rng.choice(q, 300)
            base = predict(models, bg[sel], np.full(300, k))
            for src, (lib, cp) in sources.items():
                Z, y, *_ = minute_sim.simulate_n(bg, sel, lib, cp, rng, c1)
                rows.append(dict(db=db, site_id=s, source=src, added=y.mean(), before=base.mean(),
                                 after=predict(models, Z, np.full(300, k)).mean()))
    e = pd.DataFrame(rows); e.to_csv(TAB / "source_control_sites.csv", index=False)
    print(e.groupby(["db", "source"])[["added", "before", "after"]].mean().round(3))
    pool["n"] = len(D); (TAB / "injection_summary.json").write_text(json.dumps(pool, indent=1)); print(json.dumps(pool))


def resources(models):
    import psutil
    X, _ = sa_windows.load_bank(); X = X[:1500]
    m = models[0]; t0 = time.time(); m.predict(X); dt = time.time() - t0
    r = dict(device=str(cnn.DEV), params=sum(p.numel() for p in m.net.parameters()), seconds_1500_windows=dt,
             peak_rss_gb=psutil.Process().memory_info().peak_wset / 1e9 if sys.platform == "win32" else None)
    (TAB / f"resources_{cnn.DEV.type}.json").write_text(json.dumps(r, indent=1)); print(r)


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    ms = load_models()
    for s in sys.argv[1:] or ["real", "inject", "resources"]:
        {"real": real, "inject": inject, "resources": resources}[s](ms)
