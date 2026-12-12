"""Round 28: compliant, CNN on the 15 x 25 grid blended with round 27's LightGBM.

Same data as round 27 (declared variants c25_a + c25_b, 150k each). Per grouped fold (checkpointed in
artifacts/round28/fold_<k>.npz): round 27's selected LightGBM config (big|w0.5) and src/models/cnn.py
(width 16, 10 epochs). Blend share = (1 - a) * lgb + a * cnn, a in A. Selection rule fixed in advance:
lowest worst-case grouped RMSE over c25_a / c25_b (a = 0 means LightGBM alone, i.e. round 27).
`final` reuses round 27's saved boosters and trains the CNN on all windows.

Run: python -m src.models.round28 cv final
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from src import config as C
from src.data import io
from src.evaluation import cv, splits
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27
from src.synth import dataset

OUT = C.ARTIFACTS / "round28"
VARS = round27.VARS
A = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
LGB_CONFIG = "big|w0.5"
EPOCHS = 10
torch.set_num_threads(12)


def cubes():
    return {v: dataset.load(v, round27.PER)["X"] for v in VARS}


def cross_validate():
    OUT.mkdir(parents=True, exist_ok=True)
    L = {v: round27.load(v) for v in VARS}
    X = cubes()
    names = L[VARS[0]][2]
    td = {k: np.concatenate([L[v][0][k] for v in VARS]) for k in L[VARS[0]][0]}
    tF = np.concatenate([L[v][1] for v in VARS]); tX = np.concatenate([X[v] for v in VARS])
    for k in range(splits.N_FOLDS):
        ck = OUT / f"fold_{k}.npz"
        if ck.exists():
            continue
        tr = (td["bg_fold"] != k) & (td["clip_fold"] != k)
        m = round27.fit_all(tF[tr], {kk: vv[tr] for kk, vv in td.items()}, names)
        net = cnn.CNNModel(epochs=EPOCHS).fit(tX[tr].astype(float), td["y"][tr], td["present"][tr])
        save = {}
        for v in VARS:
            va = (L[v][0]["bg_fold"] == k) & (L[v][0]["clip_fold"] == k)
            save[f"{v}_idx"] = np.flatnonzero(va)
            save[f"{v}_lgb"] = round27.configs(round27.predict_all(m, L[v][1][va]))[LGB_CONFIG]
            save[f"{v}_cnn"] = net.predict(X[v][va].astype(float))
        np.savez(ck, **save)
        print("fold", k, "done", flush=True)
    rows = []
    for a in A:
        r = {"a_cnn": a}
        for v in VARS:
            e = []
            for k in range(splits.N_FOLDS):
                z = np.load(OUT / f"fold_{k}.npz")
                p = (1 - a) * z[f"{v}_lgb"] + a * z[f"{v}_cnn"]
                e.append(p - L[v][0]["y"][z[f"{v}_idx"]])
            r[v] = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
        r["worst"] = max(r[v] for v in VARS); rows.append(r)
    tab = pd.DataFrame(rows).sort_values("worst")
    print(tab.round(4).to_string(index=False), flush=True)
    tab.to_csv(C.REPORTS / "tables" / "round28_cv.csv", index=False)


def final():
    a = float(pd.read_csv(C.REPORTS / "tables" / "round28_cv.csv").sort_values("worst").iloc[0]["a_cnn"])
    cfg = json.loads((round27.OUT / "config.json").read_text())
    assert cfg["config"] == LGB_CONFIG
    names = cfg["feature_names"]
    m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["direct", "big", "t", "r"]}
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    cols = cv.select(an, exclude=("rawnorm",))
    assert [an[i] for i in cols] + excess.NAMES == names
    Ft = np.column_stack([Fa[:, cols], XSt]).astype(np.float32)
    p_big = np.clip(m["big"].predict(Ft), 0, 1)
    p_prod = np.clip(np.clip(m["t"].predict(Ft), 0, 1) * np.clip(m["r"].predict(Ft), 0, 1), 0, 1)
    p_lgb = 0.5 * p_big + 0.5 * p_prod
    if a > 0:
        L = {v: round27.load(v) for v in VARS}; X = cubes()
        y = np.concatenate([L[v][0]["y"] for v in VARS]); pres = np.concatenate([L[v][0]["present"] for v in VARS])
        net = cnn.CNNModel(epochs=EPOCHS).fit(np.concatenate([X[v] for v in VARS]).astype(float), y, pres)
        OUT.mkdir(parents=True, exist_ok=True); net.save(OUT / "cnn_final.pt")
        p_cnn = net.predict(Xt.astype(float))
    else:
        p_cnn = np.zeros(len(Xt))
    share = np.clip((1 - a) * p_lgb + a * p_cnn, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round28.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r27 = pd.read_csv(C.SUBMISSIONS / "submission_round27.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "a_cnn", a, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r27", round(float(np.corrcoef(share, r27)[0, 1]), 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("steps", nargs="+", choices=["cv", "final"])
    for s in ap.parse_args().steps:
        {"cv": cross_validate, "final": final}[s]()
