"""Round 50: final refit of round 49's declared pick (reports/round49_declaration.md).

If the pick uses J: refit the J pair (w96e10x + w128e10, seed C.SEED) on all blocks of
c25 + c40_r + c42_r + c44_r + c49_r, then average per the pick: J alone, round 45's pair + J (DJ), or round 48's four
+ J (GJ). LightGBM L1 = round 43's final. Writes submissions/submission_round50.csv. If the pick is D or G, exits.

Run on the GPU: .venv-gpu/Scripts/python -u -m src.models.round50
"""
from __future__ import annotations

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.analysis import r38_shift as r38
from src.analysis import r49_traj as r49
from src.data import io
from src.evaluation import cv
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round35, round37, round43, round45, round48

OUT = C.ARTIFACTS / "round50"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pick = json.loads((C.REPORTS / "tables" / "round49_traj_summary.json").read_text())["pick"]
    carm, larm, a = pick.split("|"); a = float(a)
    print("pick", pick, flush=True)
    assert larm == "L1", pick
    if "J" not in carm:
        print("pick does not use J: nothing to refit, round 48 stays production", flush=True)
        return
    todo = [n for n in round37.MEMBERS if not (OUT / f"{n}_J_final.pt").exists()]
    if todo:
        R40, R42, R44, R49 = r49.load_sets()
        _, tX, ty, tp, _, _ = round35._data()
        rr = [R40, R42, R44, R49]
        X = np.concatenate([tX] + [R["X"] for R in rr]).astype(float)
        y = np.concatenate([ty] + [R["y"] for R in rr])
        p = np.concatenate([tp] + [R["present"] for R in rr])
        del tX, rr, R40, R42, R44, R49
        print("CNN windows", len(y), flush=True)
        for name in todo:
            t0 = time.time()
            cnn.CNNModel(**round37.MEMBERS[name]).fit(X, y, p).save(OUT / f"{name}_J_final.pt")
            print("final J", name, round((time.time() - t0) / 60, 1), "min", flush=True)
        del X
    paths = [OUT / f"{n}_J_final.pt" for n in round37.MEMBERS]
    if carm in ("DJ", "GJ"):
        paths += [round45.OUT / f"{n}_final.pt" for n in round37.MEMBERS]
    if carm == "GJ":
        paths += [round48.OUT / f"{n}_s47_final.pt" for n in round37.MEMBERS]
    print("CNNs averaged:", [q.name for q in paths], flush=True)
    mm = joblib.load(round43.OUT / "lgb_L1_final.joblib")
    cfg = r38.round28_cfg()
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    Ft = np.column_stack([Fa[:, cv.select(an, exclude=("rawnorm",))], XSt]).astype(np.float32)
    p_cnn = np.clip(np.mean([cnn.CNNModel.load(q).predict(Xt.astype(float)) for q in paths], 0), 0, 1)
    pl = np.clip(round27.configs(round27.predict_all(mm, Ft))[cfg], 0, 1)
    share = np.clip((1 - a) * pl + a * p_cnn, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round50.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    for ref in ["round45", "round48"]:
        r = pd.read_csv(C.SUBMISSIONS / f"submission_{ref}.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
        print("vs", ref, "corr", round(float(np.corrcoef(share, r)[0, 1]), 4),
              "mean diff", round(float(np.mean(share - r)), 4), flush=True)
    print("written", out, "pick", pick, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          flush=True)


if __name__ == "__main__":
    main()
