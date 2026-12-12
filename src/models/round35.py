"""Round 35: compliant, round 32 with a width-64 CNN (round 33 fold-0 A/B: worst 0.127 -> 0.119) plus the
round 34 LightGBM stacker (nested CV: c25_a 0.102 -> 0.088, c25_b unchanged).

cv:    per fold, width-64 CNN on the same training blocks as round 28 (LightGBM OOF reused from
       artifacts/round28/fold_<k>.npz; fold 0 reused from round 33). Reports fixed blends (weight a) and the
       nested stacker; the candidate with the lowest worst-case grouped RMSE is selected (fixed rule).
final: round 27 boosters + width-64 CNN on all windows; if the stacker was selected it is trained on all OOF
       rows and applied to the test predictions.

Run: python -m src.models.round35 cv final
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from src import config as C
from src.analysis import r34_stacker as st
from src.data import io
from src.evaluation import cv, splits
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round28

OUT = C.ARTIFACTS / "round35"
VARS = round27.VARS
A = [0.5, 0.6, 0.7, 0.8]
KW = dict(width=64, epochs=10)
PRM = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=C.SEED, num_threads=4)
torch.set_num_threads(12)


def _data():
    from src.synth import dataset
    D = {v: dataset.load(v, round27.PER) for v in VARS}
    cat = lambda k: np.concatenate([D[v][k] for v in VARS])  # noqa: E731
    return D, cat("X"), cat("y"), cat("present"), cat("bg_fold"), cat("clip_fold")


def _oof(D, out_dir=OUT):
    """Stacked OOF rows: fold, variant, stacker features, target, LightGBM, CNN."""
    out = {k: [] for k in ["fold", "var", "F", "y", "lgb", "cnn"]}
    for k in range(splits.N_FOLDS):
        z = np.load(round28.OUT / f"fold_{k}.npz"); c = np.load(out_dir / f"cnn_fold_{k}.npz")
        for vi, v in enumerate(VARS):
            idx = z[f"{v}_idx"]; pl, pc = np.clip(z[f"{v}_lgb"], 0, 1), np.clip(c[v], 0, 1)
            out["F"].append(_feat(pl, pc, D[v]["X"][idx])); out["y"].append(D[v]["y"][idx])
            out["lgb"].append(pl); out["cnn"].append(pc)
            out["fold"].append(np.full(len(idx), k)); out["var"].append(np.full(len(idx), vi))
    return {k: np.concatenate(v) for k, v in out.items()}


def _feat(pl, pc, X):
    return np.column_stack([pl, pc, pc - pl, st.meta(np.asarray(X, float))])


def cross_validate():
    OUT.mkdir(parents=True, exist_ok=True)
    D, tX, ty, tp, bf, cf = _data()
    for k in range(splits.N_FOLDS):
        ck = OUT / f"cnn_fold_{k}.npz"
        if ck.exists():
            continue
        if k == 0 and (round28.OUT / "r33_w64e10_fold0.npz").exists():
            z = np.load(round28.OUT / "r33_w64e10_fold0.npz"); np.savez(ck, **{v: z[v] for v in VARS}); continue
        z = np.load(round28.OUT / f"fold_{k}.npz")
        tr = (bf != k) & (cf != k)
        m = cnn.CNNModel(**KW).fit(tX[tr].astype(float), ty[tr], tp[tr])
        np.savez(ck, **{v: m.predict(D[v]["X"][z[f"{v}_idx"]].astype(float)) for v in VARS})
        print("fold", k, "done", flush=True)
    O = _oof(D)
    cand = {f"fixed_{a}": (1 - a) * O["lgb"] + a * O["cnn"] for a in A}
    p = np.zeros_like(O["y"])
    for k in range(splits.N_FOLDS):
        tr, te = O["fold"] != k, O["fold"] == k
        p[te] = lgb.train(PRM, lgb.Dataset(O["F"][tr], O["y"][tr]), num_boost_round=400).predict(O["F"][te])
    cand["stacker"] = p
    rows = []
    for n, q in cand.items():
        q = np.clip(q, 0, 1)
        r = {"candidate": n, **{v: float(np.sqrt(np.mean((q[O["var"] == i] - O["y"][O["var"] == i]) ** 2)))
                                for i, v in enumerate(VARS)}}
        r["worst"] = max(r[v] for v in VARS); rows.append(r)
    tab = pd.DataFrame(rows).sort_values("worst")
    print(tab.round(4).to_string(index=False), flush=True)
    tab.to_csv(C.REPORTS / "tables" / "round35_cv.csv", index=False)


def final():
    best = str(pd.read_csv(C.REPORTS / "tables" / "round35_cv.csv").sort_values("worst").iloc[0]["candidate"])
    m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["big", "t", "r"]}
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    cols = cv.select(an, exclude=("rawnorm",))
    Ft = np.column_stack([Fa[:, cols], XSt]).astype(np.float32)
    p_lgb = np.clip(0.5 * np.clip(m["big"].predict(Ft), 0, 1) + 0.5 * np.clip(
        np.clip(m["t"].predict(Ft), 0, 1) * np.clip(m["r"].predict(Ft), 0, 1), 0, 1), 0, 1)
    D, tX, ty, tp, _, _ = _data()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "cnn_final.pt").exists():
        net = cnn.CNNModel.load(OUT / "cnn_final.pt")
    else:
        net = cnn.CNNModel(**KW).fit(tX.astype(float), ty, tp); net.save(OUT / "cnn_final.pt")
    p_cnn = np.clip(net.predict(Xt.astype(float)), 0, 1)
    if best == "stacker":
        O = _oof(D)
        b = lgb.train(PRM, lgb.Dataset(O["F"], O["y"]), num_boost_round=400); b.save_model(str(OUT / "stacker.txt"))
        share = b.predict(_feat(p_lgb, p_cnn, Xt))
    else:
        a = float(best.split("_")[1]); share = (1 - a) * p_lgb + a * p_cnn
    share = np.clip(share, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round35.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r32 = pd.read_csv(C.SUBMISSIONS / "submission_round32.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "candidate", best, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r32", round(float(np.corrcoef(share, r32)[0, 1]), 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("steps", nargs="+", choices=["cv", "final"])
    for s in ap.parse_args().steps:
        {"cv": cross_validate, "final": final}[s]()
