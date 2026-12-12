"""Round 37: compliant, round 35 with the width-64 CNN replaced by the mean of two larger CNNs.

Members (tied in the round 36 fold-0 A/B): width 96 with excess maps (0.1134) and width 128 (0.1135); width 64 was
0.1193. LightGBM (round 27/28), training windows, stacker and selection rule are those of round 35: fixed blends and
the nested stacker are candidates, and the lowest worst-case grouped RMSE is selected. Every network is checkpointed.

Run on the GPU: .venv-gpu/Scripts/python -m src.models.round37 cv final
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.data import io
from src.evaluation import cv, splits
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round28, round35

OUT = C.ARTIFACTS / "round37"
VARS = round27.VARS
MEMBERS = {"w96e10x": dict(width=96, epochs=10, excess=True), "w128e10": dict(width=128, epochs=10)}


def cross_validate():
    OUT.mkdir(parents=True, exist_ok=True)
    D, tX, ty, tp, bf, cf = round35._data()
    for k in range(splits.N_FOLDS):
        z = np.load(round28.OUT / f"fold_{k}.npz")
        tr = (bf != k) & (cf != k)
        preds = []
        for name, kw in MEMBERS.items():
            ck, r36 = OUT / f"{name}_fold_{k}.npz", round28.OUT / f"r36_{name}_fold0.npz"
            if not ck.exists():
                if k == 0 and r36.exists():
                    q = np.load(r36); np.savez(ck, **{v: q[v] for v in VARS})
                else:
                    t0 = time.time()
                    m = cnn.CNNModel(**kw).fit(tX[tr].astype(float), ty[tr], tp[tr])
                    np.savez(ck, **{v: m.predict(D[v]["X"][z[f"{v}_idx"]].astype(float)) for v in VARS})
                    print("fold", k, name, round((time.time() - t0) / 60, 1), "min", flush=True)
            preds.append(np.load(ck))
        np.savez(OUT / f"cnn_fold_{k}.npz", **{v: np.mean([q[v] for q in preds], 0) for v in VARS})
    O = round35._oof(D, OUT)
    cand = {f"fixed_{a}": (1 - a) * O["lgb"] + a * O["cnn"] for a in round35.A}
    p = np.zeros_like(O["y"])
    for k in range(splits.N_FOLDS):
        tr, te = O["fold"] != k, O["fold"] == k
        p[te] = lgb.train(round35.PRM, lgb.Dataset(O["F"][tr], O["y"][tr]), num_boost_round=400).predict(O["F"][te])
    cand["stacker"] = p
    rows = []
    for n, q in cand.items():
        q = np.clip(q, 0, 1)
        r = {"candidate": n, **{v: float(np.sqrt(np.mean((q[O["var"] == i] - O["y"][O["var"] == i]) ** 2)))
                                for i, v in enumerate(VARS)}}
        r["worst"] = max(r[v] for v in VARS); rows.append(r)
    tab = pd.DataFrame(rows).sort_values("worst")
    print(tab.round(4).to_string(index=False), flush=True)
    tab.to_csv(C.REPORTS / "tables" / "round37_cv.csv", index=False)


def final():
    best = str(pd.read_csv(C.REPORTS / "tables" / "round37_cv.csv").sort_values("worst").iloc[0]["candidate"])
    m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["big", "t", "r"]}
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    Ft = np.column_stack([Fa[:, cv.select(an, exclude=("rawnorm",))], XSt]).astype(np.float32)
    p_lgb = np.clip(0.5 * np.clip(m["big"].predict(Ft), 0, 1) + 0.5 * np.clip(
        np.clip(m["t"].predict(Ft), 0, 1) * np.clip(m["r"].predict(Ft), 0, 1), 0, 1), 0, 1)
    D, tX, ty, tp, _, _ = round35._data()
    preds = []
    for name, kw in MEMBERS.items():
        ck = OUT / f"{name}_final.pt"
        if ck.exists():
            net = cnn.CNNModel.load(ck)
        else:
            net = cnn.CNNModel(**kw).fit(tX.astype(float), ty, tp); net.save(ck); print("final", name, flush=True)
        preds.append(net.predict(Xt.astype(float)))
    p_cnn = np.clip(np.mean(preds, 0), 0, 1)
    if best == "stacker":
        O = round35._oof(D, OUT)
        b = lgb.train(round35.PRM, lgb.Dataset(O["F"], O["y"]), num_boost_round=400)
        b.save_model(str(OUT / "stacker.txt"))
        share = b.predict(round35._feat(p_lgb, p_cnn, Xt))
    else:
        a = float(best.split("_")[1]); share = (1 - a) * p_lgb + a * p_cnn
    share = np.clip(share, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round37.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r35 = pd.read_csv(C.SUBMISSIONS / "submission_round35.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "candidate", best, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r35", round(float(np.corrcoef(share, r35)[0, 1]), 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("steps", nargs="+", choices=["cv", "final"])
    for s in ap.parse_args().steps:
        {"cv": cross_validate, "final": final}[s]()
