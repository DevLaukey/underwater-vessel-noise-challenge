"""Fit final models on ALL synthetic blocks and save artifacts.

Configurations (artifacts/<config>/):
  baseline : LightGBM cross-entropy on engineered features (share)
             + LightGBM binary presence classifier (score)
  cnn      : CNN on raw cube (share + presence heads)
Training data: synthetic examples from simulator variant `bgaug` (real SA
backgrounds + VTUAD passages). No test data is used anywhere in training.

Run: python -m src.models.train_final baseline|cnn
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc

import lightgbm as lgb
import numpy as np

from src import config as C
from src.evaluation import cv
from src.models import zoo
from src.synth import dataset

TRAIN_VARIANT = "bgaug"


def _training_data():
    data = dataset.load(TRAIN_VARIANT)
    F, names = cv.feature_cache(data, C.INTERIM / f"feat_{TRAIN_VARIANT}_6000.npz")
    return data, F, names


def baseline():
    out = C.ARTIFACTS / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    data, F, names = _training_data()
    cols = cv.select(names, exclude=("rawnorm",))
    Fx = F[:, cols]
    t0 = time.time(); tracemalloc.start()
    reg = zoo.LGBMRegressor("cross_entropy").fit(Fx, data["y"], data["present"], [names[i] for i in cols])
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(Fx, data["present"].astype(float)), 800)
    peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    reg.b.save_model(str(out / "share_lgb.txt"))
    clf.save_model(str(out / "presence_lgb.txt"))
    meta = {"feature_names": [names[i] for i in cols], "train_variant": TRAIN_VARIANT,
            "n_train": int(len(data["y"])), "train_seconds": round(time.time() - t0, 1),
            "peak_python_mem_mb": round(peak, 1), "seed": C.SEED,
            "share_params": reg.params, "rounds": reg.rounds}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "feature_names"}, indent=1))


def round2():
    """Round-2 selection (worst case over the stress suite): LightGBM cross-entropy,
    trained on `bgaug_strong`, without absolute-level features."""
    variant, exclude = "bgaug_strong", ("rawnorm", "level")
    out = C.ARTIFACTS / "round2_final"
    out.mkdir(parents=True, exist_ok=True)
    data = dataset.load(variant)
    F, names = cv.feature_cache(data, C.INTERIM / f"feat_{variant}_6000.npz")
    cols = cv.select(names, exclude=exclude)
    Fx = F[:, cols]
    t0 = time.time()
    reg = zoo.LGBMRegressor("cross_entropy").fit(Fx, data["y"], data["present"], [names[i] for i in cols])
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(Fx, data["present"].astype(float)), 800)
    reg.b.save_model(str(out / "share_lgb.txt"))
    clf.save_model(str(out / "presence_lgb.txt"))
    meta = {"feature_names": [names[i] for i in cols], "train_variant": variant, "excluded_families": exclude,
            "n_train": int(len(data["y"])), "train_seconds": round(time.time() - t0, 1), "seed": C.SEED,
            "selection": "lowest worst-case RMSE over reports/tables/round2_suite.csv (constructed data only)"}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print({k: v for k, v in meta.items() if k != "feature_names"})


def cnn():
    from src.models.cnn import CNNModel
    out = C.ARTIFACTS / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    data = dataset.load(TRAIN_VARIANT)
    t0 = time.time()
    m = CNNModel().fit(data["X"], data["y"], data["present"])
    m.save(out / "cnn.pt")
    meta = {"train_variant": TRAIN_VARIANT, "n_train": int(len(data["y"])), "params": m.params,
            "train_seconds": round(time.time() - t0, 1), "seed": C.SEED}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    for g in sys.argv[1:]:
        globals()[g]()
