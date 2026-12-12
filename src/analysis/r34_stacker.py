"""Round 34 A/B: learned stacker vs round 32's fixed blend (0.4 LightGBM + 0.6 width-32 CNN).

Inputs: out-of-fold predictions on each fold's validation rows (artifacts/round28/fold_<k>.npz LightGBM,
artifacts/round32/cnn_fold_<k>.npz CNN), plus cheap per-window level statistics from the minute x band cube.
Evaluation is nested: for each outer fold k the stacker trains on the other folds' OOF rows (both variants)
and predicts fold k, so every reported number is out of sample. Judged by worst of c25_a / c25_b.
"""
import json

import lightgbm as lgb
import numpy as np

from src import config as C
from src.evaluation import splits
from src.models import round27, round28
from src.synth import dataset

VARS = round27.VARS
R32 = C.ARTIFACTS / "round32"


def meta(X):
    """Level statistics a stacker can use to decide which model to trust (X: n x 15 min x 25 bands, dB, NaN gaps)."""
    m = np.nanmean(X, axis=2)                                   # per-minute level
    b = np.nanmean(X, axis=1)                                   # per-band level
    med = np.nanmedian(m, axis=1, keepdims=True)
    return np.column_stack([np.nanmean(X, axis=(1, 2)), np.nanmax(m, 1) - med[:, 0], np.nanstd(m, 1),
                            np.nanmean(m > med + 3, 1), np.nanstd(b, 1), np.mean(np.isnan(X), axis=(1, 2)),
                            np.nanmean(b[:, :8], 1) - np.nanmean(b[:, 17:], 1)])


def rows():
    D = {v: dataset.load(v, round27.PER) for v in VARS}
    R = []
    for k in range(splits.N_FOLDS):
        z = np.load(round28.OUT / f"fold_{k}.npz"); c = np.load(R32 / f"cnn_fold_{k}.npz")
        for vi, v in enumerate(VARS):
            idx = z[f"{v}_idx"]; pl, pc = np.clip(z[f"{v}_lgb"], 0, 1), np.clip(c[v], 0, 1)
            F = np.column_stack([pl, pc, pc - pl, meta(D[v]["X"][idx].astype(float))])
            R.append((k, vi, F, D[v]["y"][idx], 0.4 * pl + 0.6 * pc))
    return R


def main():
    R = rows()
    fold = np.concatenate([np.full(len(r[3]), r[0]) for r in R]); var = np.concatenate([np.full(len(r[3]), r[1]) for r in R])
    F = np.concatenate([r[2] for r in R]); y = np.concatenate([r[3] for r in R]); base = np.concatenate([r[4] for r in R])
    preds = {"fixed_0.6": base, "linear": np.zeros_like(y), "lgb_small": np.zeros_like(y), "lgb_preds_only": np.zeros_like(y)}
    prm = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=C.SEED, num_threads=4)
    for k in range(splits.N_FOLDS):
        tr, te = fold != k, fold == k
        A = np.column_stack([F[tr, :2], np.ones(tr.sum())]); w = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        preds["linear"][te] = np.column_stack([F[te, :2], np.ones(te.sum())]) @ w
        for name, cols in [("lgb_small", slice(None)), ("lgb_preds_only", slice(0, 3))]:
            b = lgb.train(prm, lgb.Dataset(F[tr][:, cols], y[tr]), num_boost_round=400)
            preds[name][te] = b.predict(F[te][:, cols])
    rep = {}
    for n, p in preds.items():
        p = np.clip(p, 0, 1)
        r = {VARS[i]: round(float(np.sqrt(np.mean((p[var == i] - y[var == i]) ** 2))), 4) for i in range(len(VARS))}
        rep[n] = {**r, "worst": max(r.values())}
    print(json.dumps(rep, indent=1), flush=True)
    (C.REPORTS / "tables" / "round34_stacker.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
