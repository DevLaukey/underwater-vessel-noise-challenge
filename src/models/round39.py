"""Round 39: round 37's final models as a fixed 0.2 LightGBM / 0.8 CNN blend, no stacker.

Chosen by round 38's pre-declared rule (reports/round38_declaration.md): the stacker lost to fixed blends on
shifted-variant mean and worst RMSE, so selection now uses shifted worst case alongside in-distribution CV.
fixed_0.8 is best on shifted worst (0.145 vs stacker 0.173) and shifted mean (0.116 vs 0.123), at a cost of
0.005 on in-distribution worst-case CV (0.1188 vs 0.1139). Inference only: no model is retrained.

Run: .venv-gpu/Scripts/python -u -m src.models.round39
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.data import io
from src.evaluation import cv
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round37

A = 0.8


def main():
    m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["big", "t", "r"]}
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    Ft = np.column_stack([Fa[:, cv.select(an, exclude=("rawnorm",))], XSt]).astype(np.float32)
    p_lgb = np.clip(0.5 * np.clip(m["big"].predict(Ft), 0, 1) + 0.5 * np.clip(
        np.clip(m["t"].predict(Ft), 0, 1) * np.clip(m["r"].predict(Ft), 0, 1), 0, 1), 0, 1)
    preds = [cnn.CNNModel.load(round37.OUT / f"{name}_final.pt").predict(Xt.astype(float)) for name in round37.MEMBERS]
    p_cnn = np.clip(np.mean(preds, 0), 0, 1)
    share = np.clip((1 - A) * p_lgb + A * p_cnn, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round39.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r37 = pd.read_csv(C.SUBMISSIONS / "submission_round37.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r37", round(float(np.corrcoef(share, r37)[0, 1]), 4),
          "mean diff vs r37", round(float(np.mean(share - r37)), 4), flush=True)


if __name__ == "__main__":
    main()
