"""Common cross-validation runner over the block-structured synthetic data."""
from __future__ import annotations

import time
import tracemalloc

import numpy as np

from src.evaluation import metrics, splits
from src.features import acoustic

REGIMES = {
    "grouped": splits.grouped_masks,      # primary: site AND hull held out
    "site": splits.site_only_masks,       # station holdout only
}


def feature_cache(data, cache_path=None):
    if cache_path is not None and cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        return z["F"], list(z["names"])
    F, names = acoustic.compute(data["X"])
    if cache_path is not None:
        np.savez(cache_path, F=F, names=np.array(names))
    return F, names


def select(names, families=None, exclude=()):
    keep = [i for i, n in enumerate(names)
            if (families is None or acoustic.family_of(n) in families) and acoustic.family_of(n) not in exclude]
    return keep


def run(data, F, names, model_factory, regime="grouped", cols=None, folds=range(splits.N_FOLDS),
        track_memory=False, train_data=None, train_F=None):
    """Validation always uses `data`/`F`. If train_data/train_F are given (same
    block structure, e.g. an augmented simulator variant), models are fitted on
    their training blocks instead."""
    cols = list(range(F.shape[1])) if cols is None else cols
    Fx = F[:, cols]
    sub_names = [names[i] for i in cols]
    y, pres = data["y"], data["present"]
    td = train_data if train_data is not None else data
    tFx = train_F[:, cols] if train_F is not None else Fx
    oof = np.full(len(y), np.nan)
    score = np.full(len(y), np.nan)
    fold_rmse, t0 = [], time.time()
    if track_memory:
        tracemalloc.start()
    for k in folds:
        if regime == "random":
            tr, va = splits.random_masks(len(y), k)
            tr = splits.random_masks(len(td["y"]), k)[0]
        else:
            _, va = REGIMES[regime](data["bg_fold"], data["clip_fold"], k)
            tr, _ = REGIMES[regime](td["bg_fold"], td["clip_fold"], k)
        m = model_factory().fit(tFx[tr], td["y"][tr], td["present"][tr], sub_names)
        oof[va] = m.predict(Fx[va])
        score[va] = m.predict_proba(Fx[va]) if hasattr(m, "predict_proba") else oof[va]
        fold_rmse.append(metrics.regression_report(y[va], oof[va])["rmse"])
    peak = tracemalloc.get_traced_memory()[1] / 1e6 if track_memory else float("nan")
    if track_memory:
        tracemalloc.stop()
    va_all = np.isfinite(oof)
    rep = metrics.regression_report(y[va_all], oof[va_all])
    rep["auc"] = metrics.auc(pres[va_all], score[va_all])
    rep["fold_rmse"] = [round(r, 5) for r in fold_rmse]
    rep["train_s"] = round(time.time() - t0, 1)
    rep["peak_mem_mb"] = round(peak, 1)
    rep["rmse_ci95"] = [round(v, 5) for v in metrics.bootstrap_rmse_ci(
        y[va_all], oof[va_all], groups=data["clip"][va_all], n_boot=500)]
    return rep, oof, score
