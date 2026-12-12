"""Round 41: round 39 with domain-randomized CNNs (adopted only if round 40's declared rule picks arm B).

Both round 37 CNN configs refit on all blocks of c25_a + c25_b + c40_r (artifacts/round40/c40_r.npz); fixed
0.2 LightGBM (round 27 final boosters) / 0.8 CNN blend, no stacker, no new CV (reports/round40_declaration.md).

Run on the GPU: .venv-gpu/Scripts/python -u -m src.models.round41
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.analysis import r40_dr
from src.data import io
from src.evaluation import cv
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round35, round37

OUT = C.ARTIFACTS / "round41"
A = 0.8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, tX, ty, tp, _, _ = round35._data()
    R = r40_dr.c40_r()
    X = np.concatenate([tX, R["X"]]).astype(float)
    y, p = np.concatenate([ty, R["y"]]), np.concatenate([tp, R["present"]])
    print("training windows", len(y), flush=True)
    for name, kw in round37.MEMBERS.items():
        ck = OUT / f"{name}_final.pt"
        if not ck.exists():
            t0 = time.time()
            cnn.CNNModel(**kw).fit(X, y, p).save(ck)
            print("final", name, round((time.time() - t0) / 60, 1), "min", flush=True)
    del X
    m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["big", "t", "r"]}
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    Ft = np.column_stack([Fa[:, cv.select(an, exclude=("rawnorm",))], XSt]).astype(np.float32)
    p_lgb = np.clip(0.5 * np.clip(m["big"].predict(Ft), 0, 1) + 0.5 * np.clip(
        np.clip(m["t"].predict(Ft), 0, 1) * np.clip(m["r"].predict(Ft), 0, 1), 0, 1), 0, 1)
    p_cnn = np.clip(np.mean([cnn.CNNModel.load(OUT / f"{n}_final.pt").predict(Xt.astype(float))
                             for n in round37.MEMBERS], 0), 0, 1)
    share = np.clip((1 - A) * p_lgb + A * p_cnn, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round41.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r39 = pd.read_csv(C.SUBMISSIONS / "submission_round39.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r39", round(float(np.corrcoef(share, r39)[0, 1]), 4),
          "mean diff vs r39", round(float(np.mean(share - r39)), 4), flush=True)


if __name__ == "__main__":
    main()
