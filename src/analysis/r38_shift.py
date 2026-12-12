"""Round 38: robustness of round 37's candidates to simulator shift (reports/round38_declaration.md).

Fold-0 models (LightGBM big|w0.5, width-96 excess + width-128 CNNs) are trained on round 27's c25_a + c25_b
training blocks; the round 37 stacker is retrained on OOF folds 1-3. All are scored on block (0, 0) windows of
pre-declared shifted variants. Evaluation only; nothing here feeds a submission.

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r38_shift
"""
from __future__ import annotations

import json
from dataclasses import replace

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.evaluation import cv
from src.features import acoustic, excess
from src.models import cnn, round25, round27, round35, round37
from src.synth import dataset, minute_dataset

OUT = C.ARTIFACTS / "round38"
PER = 4000
SEED = C.SEED + 38
B = round25.VARIANTS["c25_b"]
SHIFTS = {
    "sh_chan_hi": replace(B, tilt_sd_db_per_decade=6.0, ripple_db=3.0, p_lowcut=0.5),
    "sh_chan_lo": replace(B, tilt_sd_db_per_decade=1.0, ripple_db=0.5, p_lowcut=0.0),
    "sh_faint": replace(B, snr_db_range=(-20.0, 10.0)),
    "sh_loud": replace(B, snr_db_range=(-5.0, 25.0)),
    "sh_blocks": replace(B, p_fine=0.2, p_long=0.4),
    "sh_bg": replace(B, p_bg_aug=1.0, bg_tilt_sd_db_per_decade=6.0, bg_gain_sd_db=6.0),
    "sh_dist": replace(B, p_distract=0.8, distract_snr_db_range=(-5.0, 20.0)),
    "sh_present_lo": replace(B, p_present=0.3),
    "sh_a_present_hi": replace(round25.VARIANTS["c25_a"], p_present=0.9),
}


def _windows(name, cfg):
    p = OUT / f"win_{name}.npz"
    if not p.exists():
        d = minute_dataset.generate(name, PER, seed=SEED, blocks=[(0, 0)], cfg=cfg)
        F, names = acoustic.compute(d["X"]); XS, _ = excess.compute(d["X"])
        Fl = np.column_stack([F[:, cv.select(names, exclude=("rawnorm",))], XS]).astype(np.float32)
        np.savez(p, X=d["X"], y=d["y"], F=Fl)
        print("generated", name, d["X"].shape, "mean", round(float(d["y"].mean()), 3), flush=True)
    return np.load(p)


def _models():
    D, tX, ty, tp, bf, cf = round35._data()
    tr = (bf != 0) & (cf != 0)
    lp = OUT / "lgb_fold0.joblib"
    if lp.exists():
        m = joblib.load(lp)
    else:
        L = {v: round27.load(v) for v in round27.VARS}
        td = {k: np.concatenate([L[v][0][k] for v in round27.VARS]) for k in L[round27.VARS[0]][0]}
        tF = np.concatenate([L[v][1] for v in round27.VARS])
        assert np.array_equal(td["y"], ty)
        m = round27.fit_all(tF[tr], {k: v[tr] for k, v in td.items()}, L[round27.VARS[0]][2])
        joblib.dump(m, lp); print("lgb fold 0 trained", flush=True)
    nets = {}
    for name, kw in round37.MEMBERS.items():
        ck = OUT / f"{name}_fold0.pt"
        if ck.exists():
            nets[name] = cnn.CNNModel.load(ck)
        else:
            nets[name] = cnn.CNNModel(**kw).fit(tX[tr].astype(float), ty[tr], tp[tr]); nets[name].save(ck)
            print("cnn", name, "fold 0 trained", flush=True)
    O = round35._oof(D, round37.OUT)
    k = O["fold"] != 0
    stk = lgb.train(round35.PRM, lgb.Dataset(O["F"][k], O["y"][k]), num_boost_round=400)
    return D, m, nets, stk


def _candidates(m, nets, stk, X, F):
    pl = np.clip(round27.configs(round27.predict_all(m, F))[round28_cfg()], 0, 1)
    pc = np.clip(np.mean([n.predict(X.astype(float)) for n in nets.values()], 0), 0, 1)
    c = {"lgb": pl, "cnn": pc, **{f"fixed_{a}": (1 - a) * pl + a * pc for a in round35.A}}
    c["stacker"] = stk.predict(round35._feat(pl, pc, X))
    return {k: np.clip(v, 0, 1) for k, v in c.items()}


def round28_cfg():
    from src.models import round28
    return round28.LGB_CONFIG


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D, m, nets, stk = _models()
    sets = {}
    for v in round27.VARS:                       # in-distribution reference: block (0, 0) of the training data
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    for name, cfg in SHIFTS.items():
        z = _windows(name, cfg); sets[name] = (z["X"], z["y"], z["F"])
    rows = []
    for name, (X, y, F) in sets.items():
        for cand, p in _candidates(m, nets, stk, X, F).items():
            rows.append({"set": name, "candidate": cand, "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                         "bias": float(np.mean(p - y))})
        print("scored", name, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round38_shift.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    sh = [s for s in SHIFTS]
    piv["shift_mean"] = piv[sh].mean(1); piv["shift_worst"] = piv[sh].max(1)
    piv["indist_worst"] = piv[round27.VARS].max(1)
    piv = piv.sort_values("shift_worst")
    print(piv.round(4).T.to_string(), flush=True)
    (C.REPORTS / "tables" / "round38_shift_summary.json").write_text(json.dumps(piv.round(5).to_dict(), indent=1))


if __name__ == "__main__":
    main()
