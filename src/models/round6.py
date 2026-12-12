"""Round 6: minute-grid / 2-minute-excerpt construction (src/synth/minute_sim.py).

Steps (each cached):
  data   build the block-structured set for a minute_sim variant + features
  old    score the submitted LightGBM (artifacts/baseline) on that set's diagonal blocks
  cv     grouped CV (site AND hull held out) of LightGBM trained on the variant

Run: python -m src.models.round6 data old cv --variant m3_base
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np

from src import config as C
from src.evaluation import cv, metrics, splits
from src.models import zoo
from src.synth import dataset, minute_dataset

OUT = C.ARTIFACTS / "round6"


def load(variant, per_block=6000):
    path = dataset.path_for(variant, per_block)
    if not path.exists():
        dataset.save(minute_dataset.generate(variant, per_block), path)
    d = dataset.load(variant, per_block)
    F, names = cv.feature_cache(d, C.INTERIM / f"feat_{variant}_{per_block}.npz")
    return d, F, names


def score_old(variant):
    d, F, names = load(variant)
    cfg = json.loads((C.ARTIFACTS / "baseline" / "config.json").read_text())
    idx = [names.index(n) for n in cfg["feature_names"]]
    p = np.clip(lgb.Booster(model_file=str(C.ARTIFACTS / "baseline" / "share_lgb.txt")).predict(F[:, idx]), 0, 1)
    diag = d["bg_fold"] == d["clip_fold"]
    rep = metrics.regression_report(d["y"][diag], p[diag])
    print(f"old submitted LightGBM on {variant} diagonal blocks: rmse {rep['rmse']:.4f} "
          f"(mean pred {p[diag].mean():.3f}, mean y {d['y'][diag].mean():.3f})")
    return rep


def run_cv(variant, exclude=("rawnorm",), tag=""):
    d, F, names = load(variant)
    cols = cv.select(names, exclude=exclude)
    rep, oof, _ = cv.run(d, F, names, lambda: zoo.LGBMRegressor("cross_entropy"), cols=cols)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"oof_{variant}{tag}.npy", oof)
    print(f"grouped CV LightGBM on {variant}{tag}: rmse {rep['rmse']:.4f} folds {rep['fold_rmse']} auc {rep['auc']:.3f}")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+")
    ap.add_argument("--variant", default="m3_base")
    a = ap.parse_args()
    for s in a.steps:
        {"data": lambda: load(a.variant), "old": lambda: score_old(a.variant), "cv": lambda: run_cv(a.variant)}[s]()
