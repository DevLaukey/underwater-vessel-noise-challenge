"""Round 48: final refit of round 47's declared pick (reports/round47_declaration.md).

Pick G|L1|0.9: round 45's final CNN pair plus the same pair refit with seed C.SEED + 47 on all blocks of
c25 + c40_r + c42_r + c44_r (round 45's data), 4 CNNs averaged; LightGBM L1 = round 43's final; CNN weight 0.9.
Writes submissions/submission_round48.csv (presence score from round 27's classifier, as before).

Run on the GPU: .venv-gpu/Scripts/python -u -m src.models.round48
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
from src.analysis import r40_dr as r40
from src.analysis import r42_dr2 as r42
from src.analysis import r44_dr3 as r44
from src.data import io
from src.evaluation import cv
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round35, round37, round43, round45

OUT = C.ARTIFACTS / "round48"
SEED2 = C.SEED + 47


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pick = json.loads((C.REPORTS / "tables" / "round47_ens_summary.json").read_text())["pick"]
    carm, larm, a = pick.split("|"); a = float(a)
    print("pick", pick, flush=True)
    assert carm == "G" and larm == "L1", pick
    todo = [n for n in round37.MEMBERS if not (OUT / f"{n}_s47_final.pt").exists()]
    if todo:
        R40 = r42.rand_set("c40_r_parts", r38.SHIFTS, r40.R_PER, r40.R_SEED)
        R42 = r42.rand_set("c42_r", r42.c42_configs(), 150, C.SEED + 42)
        r42.OUT = r44.OUT
        R44 = r42.rand_set("c44_r", r44.c44_configs(), r44.R44_PER, C.SEED + 44)
        _, tX, ty, tp, _, _ = round35._data()
        X = np.concatenate([tX, R40["X"], R42["X"], R44["X"]]).astype(float)
        y = np.concatenate([ty, R40["y"], R42["y"], R44["y"]])
        p = np.concatenate([tp, R40["present"], R42["present"], R44["present"]])
        del tX
        print("CNN windows", len(y), flush=True)
        for name in todo:
            t0 = time.time()
            cnn.CNNModel(**round37.MEMBERS[name], seed=SEED2).fit(X, y, p).save(OUT / f"{name}_s47_final.pt")
            print("final", name, "seed", SEED2, round((time.time() - t0) / 60, 1), "min", flush=True)
        del X
    mm = joblib.load(round43.OUT / "lgb_L1_final.joblib")
    cfg = r38.round28_cfg()
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    Ft = np.column_stack([Fa[:, cv.select(an, exclude=("rawnorm",))], XSt]).astype(np.float32)
    paths = [round45.OUT / f"{n}_final.pt" for n in round37.MEMBERS] + \
            [OUT / f"{n}_s47_final.pt" for n in round37.MEMBERS]
    p_cnn = np.clip(np.mean([cnn.CNNModel.load(q).predict(Xt.astype(float)) for q in paths], 0), 0, 1)
    pl = np.clip(round27.configs(round27.predict_all(mm, Ft))[cfg], 0, 1)
    share = np.clip((1 - a) * pl + a * p_cnn, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round48.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r45 = pd.read_csv(C.SUBMISSIONS / "submission_round45.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "pick", pick, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r45", round(float(np.corrcoef(share, r45)[0, 1]), 4),
          "mean diff vs r45", round(float(np.mean(share - r45)), 4), flush=True)


if __name__ == "__main__":
    main()
