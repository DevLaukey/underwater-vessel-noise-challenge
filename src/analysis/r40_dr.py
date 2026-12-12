"""Round 40: domain-randomized CNN training, fold-0 A/B (reports/round40_declaration.md).

A = round 38's fold-0 CNNs (c25_a + c25_b); B = same CNN configs trained on c25_a + c25_b + c40_r (round 38's
nine shifted settings, 400 windows per block each). Scored on in-distribution block (0, 0), round 38's shifted
sets (reference) and new held-out compound shifts (decide). Evaluation only.

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r40_dr
"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.analysis import r38_shift as r38
from src.evaluation import cv
from src.features import acoustic, excess
from src.models import cnn, round25, round27, round35, round37
from src.synth import dataset, minute_dataset

OUT = C.ARTIFACTS / "round40"
R_PER = 400
R_SEED = C.SEED + 40
H_SEED = C.SEED + 4040
B = round25.VARIANTS["c25_b"]
CH = dict(tilt_sd_db_per_decade=6.0, ripple_db=3.0, p_lowcut=0.5)
DI = dict(p_distract=0.8, distract_snr_db_range=(-5.0, 20.0))
HOLDOUT = {
    "ho_chan_dist": replace(B, **CH, **DI),
    "ho_faint_bg": replace(B, snr_db_range=(-20.0, 10.0), p_bg_aug=1.0, bg_tilt_sd_db_per_decade=6.0, bg_gain_sd_db=6.0),
    "ho_loud_blocks": replace(B, snr_db_range=(-5.0, 25.0), p_fine=0.2, p_long=0.4),
    "ho_dist_lo": replace(B, p_present=0.3, **DI),
    "ho_mid": replace(B, tilt_sd_db_per_decade=4.5, ripple_db=2.25, p_lowcut=0.35, p_distract=0.65,
                      distract_snr_db_range=(-10.0, 17.5)),
    "ho_a_chan_hi": replace(round25.VARIANTS["c25_a"], **CH),
}


def c40_r():
    """Randomized training set: every round 38 shifted setting, all 25 blocks."""
    p = OUT / "c40_r.npz"
    if p.exists():
        return dict(np.load(p))
    parts = []
    for name, cfg in r38.SHIFTS.items():
        d = minute_dataset.generate(name, R_PER, seed=R_SEED, cfg=cfg)
        parts.append({k: d[k] for k in ["X", "y", "present", "bg_fold", "clip_fold"]})
        print("generated train", name, d["X"].shape, flush=True)
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    np.savez(p, **d)
    return d


def holdout(name, cfg):
    p = OUT / f"win_{name}.npz"
    if not p.exists():
        d = minute_dataset.generate(name, r38.PER, seed=H_SEED, blocks=[(0, 0)], cfg=cfg)
        F, names = acoustic.compute(d["X"]); XS, _ = excess.compute(d["X"])
        Fl = np.column_stack([F[:, cv.select(names, exclude=("rawnorm",))], XS]).astype(np.float32)
        np.savez(p, X=d["X"], y=d["y"], F=Fl)
        print("generated holdout", name, "mean", round(float(d["y"].mean()), 3), flush=True)
    return np.load(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D, tX, ty, tp, bf, cf = round35._data()
    tr = (bf != 0) & (cf != 0)
    R = c40_r()
    rt = (R["bg_fold"] != 0) & (R["clip_fold"] != 0)
    bX = np.concatenate([tX[tr], R["X"][rt]]).astype(float)
    by, bp = np.concatenate([ty[tr], R["y"][rt]]), np.concatenate([tp[tr], R["present"][rt]])
    print("arm B training windows", len(by), "of which c40_r", int(rt.sum()), flush=True)
    arms = {"A": {n: cnn.CNNModel.load(r38.OUT / f"{n}_fold0.pt") for n in round37.MEMBERS}, "B": {}}
    for name, kw in round37.MEMBERS.items():
        ck = OUT / f"{name}_fold0_B.pt"
        if not ck.exists():
            t0 = time.time()
            m = cnn.CNNModel(**kw).fit(bX, by, bp); m.save(ck)
            print("arm B", name, round((time.time() - t0) / 60, 1), "min", flush=True)
        arms["B"][name] = cnn.CNNModel.load(ck)
    del bX
    lgbm = joblib.load(r38.OUT / "lgb_fold0.joblib")
    sets = {}
    for v in round27.VARS:
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    for name in r38.SHIFTS:
        z = np.load(r38.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name, cfg in HOLDOUT.items():
        z = holdout(name, cfg); sets[name] = (z["X"], z["y"], z["F"])
    rows = []
    for s, (X, y, F) in sets.items():
        pl = np.clip(round27.configs(round27.predict_all(lgbm, F))[r38.round28_cfg()], 0, 1)
        for arm, nets in arms.items():
            pc = np.clip(np.mean([n.predict(X.astype(float)) for n in nets.values()], 0), 0, 1)
            for cand, p in {f"{arm}_cnn": pc, f"{arm}_fixed_0.8": 0.2 * pl + 0.8 * pc}.items():
                p = np.clip(p, 0, 1)
                rows.append({"set": s, "candidate": cand, "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                             "bias": float(np.mean(p - y))})
        print("scored", s, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round40_dr.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    piv["indist_worst"] = piv[round27.VARS].max(1)
    piv["r38_mean"] = piv[list(r38.SHIFTS)].mean(1); piv["r38_worst"] = piv[list(r38.SHIFTS)].max(1)
    piv["ho_mean"] = piv[list(HOLDOUT)].mean(1); piv["ho_worst"] = piv[list(HOLDOUT)].max(1)
    print(piv.round(4).T.to_string(), flush=True)
    a, b = piv.loc["A_fixed_0.8"], piv.loc["B_fixed_0.8"]
    adopt = bool(b.ho_worst < a.ho_worst and b.ho_mean < a.ho_mean and b.indist_worst <= a.indist_worst + 0.005)
    print("DECISION adopt B:", adopt, flush=True)
    (C.REPORTS / "tables" / "round40_dr_summary.json").write_text(
        json.dumps({"adopt_B": adopt, "table": piv.round(5).to_dict()}, indent=1))


if __name__ == "__main__":
    main()
