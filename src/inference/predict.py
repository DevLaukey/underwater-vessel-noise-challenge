"""Inference on Test.csv from saved artifacts -> validated submission.

Only fixed per-window transforms and saved models touch the test inputs; no
statistic is estimated from the test set.

Run: python -m src.inference.predict --config baseline --out submissions/submission_baseline.csv
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from src import config as C
from src.data import io
from src.features import acoustic
from src.inference import submission


def predict_baseline(cube, art=C.ARTIFACTS / "baseline"):
    cfg = json.loads((art / "config.json").read_text())
    F, names = acoustic.compute(cube)
    idx = [names.index(n) for n in cfg["feature_names"]]
    Fx = F[:, idx]
    share = np.clip(lgb.Booster(model_file=str(art / "share_lgb.txt")).predict(Fx), 0, 1)
    score = lgb.Booster(model_file=str(art / "presence_lgb.txt")).predict(Fx)
    return share, score


def predict_cnn(cube, art=C.ARTIFACTS / "cnn"):
    from src.models.cnn import CNNModel
    m = CNNModel.load(art / "cnn.pt")
    return m.predict(cube), m.predict_proba(cube)


def predict_ensemble(cube, art=C.ARTIFACTS / "ensemble"):
    cfg = json.loads((art / "config.json").read_text())
    s_b, p_b = predict_baseline(cube)
    s_c, p_c = predict_cnn(cube)
    w = cfg["share_weight_cnn"]
    share = (1 - w) * s_b + w * s_c
    score = (p_b + p_c) / 2
    return share, score


def predict_round2(cube):
    return predict_baseline(cube, art=C.ARTIFACTS / "round2_final")


PREDICTORS = {"baseline": predict_baseline, "cnn": predict_cnn, "ensemble": predict_ensemble,
              "round2": predict_round2}


def run(config, out_path):
    t0 = time.time()
    test = io.load_test()
    cube = io.table_to_cube(test)
    share, score = PREDICTORS[config](cube)
    share = np.clip(share, 0.0, 1.0)
    score = np.clip(score, 0.0, 1.0)
    df = submission.build(test[C.ID_COL], share, score)
    checks = submission.write(df, out_path, out_path.with_suffix(".validation.json"))
    checks["config"] = config
    checks["inference_seconds"] = round(time.time() - t0, 2)
    out_path.with_suffix(".validation.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=1))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", choices=list(PREDICTORS))
    ap.add_argument("--out", default=str(C.SUBMISSIONS / "submission.csv"))
    a = ap.parse_args()
    from pathlib import Path
    run(a.config, Path(a.out))
