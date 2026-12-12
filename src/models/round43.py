"""Round 43: final refit of round 42's declared pick (reports/round42_declaration.md).

Reads the pick "<cnn arm>|<lgb arm>|<a>" from reports/tables/round42_dr2_summary.json.
CNN B: c25 + c40_r (round 41's final CNNs are reused); C: c25 + c40_r + c42_r, refit on all blocks.
LightGBM L0: round 27 final boosters; L1: round 27 recipe refit on c25 + c40_r + c42_r, all blocks.
Writes submissions/submission_round43.csv (presence score from round 27's classifier, as before).

Run on the GPU: .venv-gpu/Scripts/python -u -m src.models.round43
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
from src.data import io
from src.evaluation import cv
from src.features import acoustic, excess
from src.inference import submission
from src.models import cnn, round27, round35, round37, round41

OUT = C.ARTIFACTS / "round43"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pick = json.loads((C.REPORTS / "tables" / "round42_dr2_summary.json").read_text())["pick"]
    carm, larm, a = pick.split("|"); a = float(a)
    print("pick", pick, flush=True)
    R40 = r42.rand_set("c40_r_parts", r38.SHIFTS, r40.R_PER, r40.R_SEED)
    R42 = r42.rand_set("c42_r", r42.c42_configs(), 150, C.SEED + 42)
    if carm == "B":
        cdir = round41.OUT
    else:
        cdir = OUT
        _, tX, ty, tp, _, _ = round35._data()
        X = np.concatenate([tX, R40["X"], R42["X"]]).astype(float)
        y = np.concatenate([ty, R40["y"], R42["y"]]); p = np.concatenate([tp, R40["present"], R42["present"]])
        del tX
        print("CNN windows", len(y), flush=True)
        for name, kw in round37.MEMBERS.items():
            ck = OUT / f"{name}_final.pt"
            if not ck.exists():
                t0 = time.time(); cnn.CNNModel(**kw).fit(X, y, p).save(ck)
                print("final", name, round((time.time() - t0) / 60, 1), "min", flush=True)
        del X
    if larm == "L0":
        m = {k: lgb.Booster(model_file=str(round27.OUT / f"{k}_lgb.txt")) for k in ["big", "t", "r"]}
        plf = lambda F: np.clip(0.5 * np.clip(m["big"].predict(F), 0, 1) + 0.5 * np.clip(  # noqa: E731
            np.clip(m["t"].predict(F), 0, 1) * np.clip(m["r"].predict(F), 0, 1), 0, 1), 0, 1)
    else:
        lp = OUT / "lgb_L1_final.joblib"
        if lp.exists():
            mm = joblib.load(lp)
        else:
            L = {v: round27.load(v) for v in round27.VARS}
            names = L[round27.VARS[0]][2]
            F = np.concatenate([L[v][1] for v in round27.VARS] + [R40["F"], R42["F"]])
            dd = {k: np.concatenate([L[v][0][k] for v in round27.VARS] + [R40[k], R42[k]]) for k in ["y", "t", "r"]}
            t0 = time.time(); mm = round27.fit_all(F, dd, names); joblib.dump(mm, lp)
            print("L1 final", round((time.time() - t0) / 60, 1), "min", flush=True)
        cfg = r38.round28_cfg()
        plf = lambda F: np.clip(round27.configs(round27.predict_all(mm, F))[cfg], 0, 1)  # noqa: E731
    clf = lgb.Booster(model_file=str(round27.OUT / "presence_lgb.txt"))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    Ft = np.column_stack([Fa[:, cv.select(an, exclude=("rawnorm",))], XSt]).astype(np.float32)
    p_cnn = np.clip(np.mean([cnn.CNNModel.load(cdir / f"{n}_final.pt").predict(Xt.astype(float))
                             for n in round37.MEMBERS], 0), 0, 1)
    share = np.clip((1 - a) * plf(Ft) + a * p_cnn, 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round43.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r41 = pd.read_csv(C.SUBMISSIONS / "submission_round41.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "pick", pick, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r41", round(float(np.corrcoef(share, r41)[0, 1]), 4),
          "mean diff vs r41", round(float(np.mean(share - r41)), 4), flush=True)


if __name__ == "__main__":
    main()
