"""Simulator-misspecification study.

Fold models (trained on a training variant, grouped CV) are evaluated on the
held-out diagonal blocks of *other* simulator variants. If the organisers'
unknown construction differs from our default assumptions, this shows how much
the RMSE moves. Only synthetic data are used.

Run: python -m src.models.robustness
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.evaluation import cv, metrics, splits
from src.models import zoo
from src.synth import dataset

EVAL_VARIANTS = ["default", "placed_only", "envelope_only", "strong_channel", "no_channel",
                 "high_snr", "low_snr", "short_passages", "p30", "p70", "p90"]
OUT = C.REPORTS / "tables"


def eval_set(variant, sources):
    path = C.INTERIM / f"synth_eval_{variant}.npz"
    if path.exists():
        z = np.load(path); d = {k: z[k] for k in z.files}
    else:
        d = dataset.generate(variant, 6000, seed=C.SEED + 7, sources=sources,
                             blocks=[(k, k) for k in range(splits.N_FOLDS)])
        dataset.save(d, path)
    F, names = cv.feature_cache(d, C.INTERIM / f"feat_eval_{variant}.npz")
    return d, F, names


def fold_models(train_variant, cols, names):
    td = dataset.load(train_variant)
    tF, tnames = cv.feature_cache(td, C.INTERIM / f"feat_{train_variant}_6000.npz")
    assert tnames == names
    models = []
    for k in range(splits.N_FOLDS):
        tr, _ = splits.grouped_masks(td["bg_fold"], td["clip_fold"], k)
        models.append(zoo.LGBMRegressor("cross_entropy").fit(tF[tr][:, cols], td["y"][tr], td["present"][tr],
                                                             [names[i] for i in cols]))
    return models


def main(train_variants=("bgaug",)):
    sources = dataset.load_sources()
    evals = {v: eval_set(v, sources) for v in EVAL_VARIANTS}
    names = evals["default"][2]
    cols = cv.select(names, exclude=("rawnorm",))
    rows = []
    for tv in train_variants:
        models = fold_models(tv, cols, names)
        for v, (d, F, _) in evals.items():
            p = np.full(len(d["y"]), np.nan)
            for k, m in enumerate(models):
                va = d["bg_fold"] == k
                p[va] = m.predict(F[va][:, cols])
            r = metrics.regression_report(d["y"], p)
            r.update(train_variant=tv, eval_variant=v, auc=metrics.auc(d["present"], p),
                     mean_true=float(d["y"].mean()), mean_pred=float(p.mean()))
            rows.append(r)
            print(f"train={tv:10s} eval={v:15s} rmse={r['rmse']:.4f} bias={r['bias']:+.4f} "
                  f"mean_y={r['mean_true']:.3f} mean_p={r['mean_pred']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    path = OUT / "robustness_misspecification.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.train_variant.isin(train_variants)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("bgaug",))
