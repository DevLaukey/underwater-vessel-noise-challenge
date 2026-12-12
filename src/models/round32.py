"""Round 32: compliant, round 28 with a width-32 CNN (round 31 fold-0 A/B: blend c25_b 0.137 -> 0.128).

Per fold: LightGBM predictions reused from artifacts/round28/fold_<k>.npz; width-32 CNN (10 epochs)
trained on the same training blocks (fold 0 reused from round 31). Blend weight a by the fixed rule
(lowest worst-case grouped RMSE). `final` reuses round 27's boosters and trains the width-32 CNN on all windows.

Run: python -m src.models.round32 cv final
"""
from __future__ import annotations

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from src import config as C
from src.data import io
from src.evaluation import cv, splits
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round28

OUT = C.ARTIFACTS / "round32"
VARS = round27.VARS
A = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
KW = dict(width=32, epochs=10)
torch.set_num_threads(12)


def _data():
    from src.synth import dataset
    D = {v: dataset.load(v, round27.PER) for v in VARS}
    cat = lambda k: np.concatenate([D[v][k] for v in VARS])  # noqa: E731
    return D, cat("X"), cat("y"), cat("present"), cat("bg_fold"), cat("clip_fold")


def cross_validate():
    OUT.mkdir(parents=True, exist_ok=True)
    D, tX, ty, tp, bf, cf = _data()
    for k in range(splits.N_FOLDS):
        ck = OUT / f"cnn_fold_{k}.npz"
        if ck.exists():
            continue
        if k == 0 and (round28.OUT / "r31_w32e10s0_fold0.npz").exists():
            z = np.load(round28.OUT / "r31_w32e10s0_fold0.npz"); np.savez(ck, **{v: z[v] for v in VARS}); continue
        z = np.load(round28.OUT / f"fold_{k}.npz")
        tr = (bf != k) & (cf != k)
        m = cnn.CNNModel(**KW).fit(tX[tr].astype(float), ty[tr], tp[tr])
        np.savez(ck, **{v: m.predict(D[v]["X"][z[f"{v}_idx"]].astype(float)) for v in VARS})
        print("fold", k, "done", flush=True)
    rows = []
    for a in A:
        r = {"a_cnn": a}
        for v in VARS:
            e = []
            for k in range(splits.N_FOLDS):
                z = np.load(round28.OUT / f"fold_{k}.npz"); c = np.load(OUT / f"cnn_fold_{k}.npz")
                e.append((1 - a) * z[f"{v}_lgb"] + a * c[v] - D[v]["y"][z[f"{v}_idx"]])
            r[v] = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
        r["worst"] = max(r[v] for v in VARS); rows.append(r)
    tab = pd.DataFrame(rows).sort_values("worst")
    print(tab.round(4).to_string(index=False), flush=True)
    tab.to_csv(C.REPORTS / "tables" / "round32_cv.csv", index=False)


def final():
    a = float(pd.read_csv(C.REPORTS / "tables" / "round32_cv.csv").sort_values("worst").iloc[0]["a_cnn"])
    m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["big", "t", "r"]}
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    cols = cv.select(an, exclude=("rawnorm",))
    Ft = np.column_stack([Fa[:, cols], XSt]).astype(np.float32)
    p_lgb = 0.5 * np.clip(m["big"].predict(Ft), 0, 1) + 0.5 * np.clip(
        np.clip(m["t"].predict(Ft), 0, 1) * np.clip(m["r"].predict(Ft), 0, 1), 0, 1)
    _, tX, ty, tp, _, _ = _data()
    net = cnn.CNNModel(**KW).fit(tX.astype(float), ty, tp)
    OUT.mkdir(parents=True, exist_ok=True); net.save(OUT / "cnn_final.pt")
    share = np.clip((1 - a) * p_lgb + a * net.predict(Xt.astype(float)), 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round32.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r28 = pd.read_csv(C.SUBMISSIONS / "submission_round28.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "a_cnn", a, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r28", round(float(np.corrcoef(share, r28)[0, 1]), 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("steps", nargs="+", choices=["cv", "final"])
    for s in ap.parse_args().steps:
        {"cv": cross_validate, "final": final}[s]()
