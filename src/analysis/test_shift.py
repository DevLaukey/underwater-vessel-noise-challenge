"""Label-free covariate-shift diagnostics: test windows vs constructed windows.

Approved by the user (2026-10-22) as a diagnostic only. Uses test *inputs*
at distribution level; no test labels, no leaderboard scores, no per-window
matching of test windows to SA background recordings. Nothing here feeds the
submission models.

Outputs (reports/tables/):
  shift_adversarial.csv     test-vs-synthetic AUC per feature set and variant
  shift_importance.csv      top features separating test from synthetic
  shift_marginals.csv       quantiles of key features: test / synth absent / synth present
  shift_synth_testlike.csv  synthetic labels/parameters binned by test-likeness

Run: python -m src.analysis.test_shift [--variants default bgaug_strong broad] [--n 20000]
"""
from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config as C
from src.data import io
from src.features import acoustic
from src.synth import dataset

KEY = ["level_win_db", "shape_slope", "shape_centroid_logf", "shape_entropy", "shape_high_minus_low",
       "temporal_range", "temporal_std", "temporal_max_minus_med", "temporal_absdiff_mean",
       "temporal_specstep_max", "temporal_comod_mean", "temporal_lag1",
       "physics_excess_min", "physics_excess_p25", "physics_excess_p50", "meta_n_missing"]
FAMS = ("level", "shape", "bandstat", "temporal", "physics", "meta")


def test_features():
    cube = io.table_to_cube(io.load_test())
    F, names = acoustic.compute(cube, FAMS)
    return pd.DataFrame(F, columns=names)


def synth_features(variant, n, seed):
    d = dataset.load(variant)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(d["y"]), n, replace=False))
    F, names = acoustic.compute(d["X"][idx], FAMS)
    info = pd.DataFrame({"y": d["y"][idx], "present": d["present"][idx], "snr_db": d["snr_db"][idx],
                         "bg_fold": d["bg_fold"][idx]})
    return pd.DataFrame(F, columns=names), info


def adversarial(Ft, Fs, cols, seed=C.SEED):
    """5-fold AUC of test-vs-synthetic; returns AUC, gain importance, OOF test-prob of synth rows."""
    X = pd.concat([Ft[cols], Fs[cols]], ignore_index=True)
    z = np.r_[np.ones(len(Ft)), np.zeros(len(Fs))]
    # Balance classes through weights so the probability is a density-ratio proxy.
    w = np.where(z == 1, len(Fs) / len(Ft), 1.0)
    oof = np.zeros(len(z))
    imp = np.zeros(len(cols))
    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=seed)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, z):
        m = lgb.train(params, lgb.Dataset(X.iloc[tr], z[tr], weight=w[tr]), 300)
        oof[va] = m.predict(X.iloc[va])
        imp += m.feature_importance("gain")
    return roc_auc_score(z, oof, sample_weight=w), pd.Series(imp / imp.sum(), cols), oof[len(Ft):]


def quantiles(s, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    return {f"q{int(q * 100):02d}": float(np.nanquantile(s, q)) for q in qs}


def main(variants, n, tag=""):
    Ft = test_features()
    rows, imps, marg, tl = [], [], [], []
    for v in variants:
        Fs, info = synth_features(v, n, C.SEED)
        sets = {"all": [c for c in Ft.columns],
                "no_level": [c for c in Ft.columns if acoustic.family_of(c) != "level"],
                "no_level_shape": [c for c in Ft.columns if acoustic.family_of(c) not in ("level", "shape")]}
        for fam in FAMS:
            sets[f"only_{fam}"] = [c for c in Ft.columns if acoustic.family_of(c) == fam]
        for sname, cols in sets.items():
            auc, imp, p = adversarial(Ft, Fs, cols)
            rows.append({"variant": v, "features": sname, "n_feat": len(cols), "auc": round(auc, 4)})
            print(v, sname, len(cols), round(auc, 4), flush=True)
            if sname in ("all", "no_level"):
                top = imp.sort_values(ascending=False).head(20)
                imps += [{"variant": v, "features": sname, "feature": k, "gain_share": round(g, 4)}
                         for k, g in top.items()]
            if sname == "no_level":
                # Which constructed windows look most like test windows?
                q = pd.qcut(p, 10, labels=False, duplicates="drop")
                g = info.assign(test_like_decile=q).groupby("test_like_decile")
                t = g.agg(n=("y", "size"), mean_share=("y", "mean"), present_rate=("present", "mean"),
                          median_snr_present=("snr_db", lambda s: float(np.median(s[np.isfinite(s)]))
                                              if np.isfinite(s).any() else np.nan)).reset_index()
                t.insert(0, "variant", v)
                tl.append(t)
        for k in KEY:
            marg.append({"variant": "test", "group": "test", "feature": k, **quantiles(Ft[k])})
            for gname, msk in [("synth_absent", ~info["present"].to_numpy()),
                               ("synth_present", info["present"].to_numpy())]:
                marg.append({"variant": v, "group": gname, "feature": k, **quantiles(Fs[k][msk])})
    out = C.REPORTS / "tables"
    pd.DataFrame(rows).to_csv(out / f"shift_adversarial{tag}.csv", index=False)
    pd.DataFrame(imps).to_csv(out / f"shift_importance{tag}.csv", index=False)
    pd.DataFrame(marg).drop_duplicates().round(3).to_csv(out / f"shift_marginals{tag}.csv", index=False)
    pd.concat(tl).round(4).to_csv(out / f"shift_synth_testlike{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["default", "bgaug_strong"])
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--tag", default="", help="suffix for the output tables, e.g. _r4")
    a = ap.parse_args()
    main(a.variants, a.n, a.tag)
