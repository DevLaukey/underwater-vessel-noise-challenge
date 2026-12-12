"""Round 47: CNN seed / architecture averaging, fold-0 A/B (reports/round47_declaration.md).

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r47_ens
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.analysis import r38_shift as r38
from src.analysis import r40_dr as r40
from src.analysis import r42_dr2 as r42
from src.analysis import r44_dr3 as r44
from src.analysis import r46_cap as r46
from src.models import cnn, round27, round35, round37
from src.synth import minute_dataset

OUT = C.ARTIFACTS / "round47"
A_GRID = [0.8, 0.9, 1.0]
H_SEED = C.SEED + 4747
SEED2 = C.SEED + 47


def holdout(name, cfg):
    p = OUT / f"win_{name}.npz"
    if not p.exists():
        d = minute_dataset.generate(name, r38.PER, seed=H_SEED, blocks=[(0, 0)], cfg=cfg)
        np.savez(p, X=d["X"], y=d["y"], F=r42._features(d["X"]))
        print("generated holdout", name, "mean", round(float(d["y"].mean()), 3), flush=True)
    return np.load(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    HO5 = r46.ho4_configs("ho5", (C.SEED + 474, C.SEED + 475))
    hsets = {name: holdout(name, cfg) for name, cfg in HO5.items()}

    D, tX, ty, tp, bf, cf = round35._data()
    tr = (bf != 0) & (cf != 0)
    R40 = r42.rand_set("c40_r_parts", r38.SHIFTS, r40.R_PER, r40.R_SEED)
    R42 = r42.rand_set("c42_r", r42.c42_configs(), 150, C.SEED + 42)
    r42_out = r42.OUT
    r42.OUT = r44.OUT
    R44 = r42.rand_set("c44_r", r44.c44_configs(), r44.R44_PER, C.SEED + 44)
    r42.OUT = r42_out
    rr = [R40, R42, R44]
    rt = [(R["bg_fold"] != 0) & (R["clip_fold"] != 0) for R in rr]

    d_nets = {n: cnn.CNNModel.load(r44.OUT / f"{n}_fold0_D.pt") for n in round37.MEMBERS}
    f_nets = {n: cnn.CNNModel.load(r46.OUT / f"{n}_fold0_F.pt") for n in r46.ARMS["F"]}
    g_nets = {}
    todo = [n for n in round37.MEMBERS if not (OUT / f"{n}_s47_fold0_G.pt").exists()]
    if todo:
        cX = np.concatenate([tX[tr]] + [R["X"][m] for R, m in zip(rr, rt)]).astype(float)
        cy = np.concatenate([ty[tr]] + [R["y"][m] for R, m in zip(rr, rt)])
        cp = np.concatenate([tp[tr]] + [R["present"][m] for R, m in zip(rr, rt)])
        print("fold-0 CNN windows", len(cy), flush=True)
        for name in todo:
            t0 = time.time()
            cnn.CNNModel(**round37.MEMBERS[name], seed=SEED2).fit(cX, cy, cp).save(OUT / f"{name}_s47_fold0_G.pt")
            print("arm G", name, "seed", SEED2, round((time.time() - t0) / 60, 1), "min", flush=True)
        del cX
    del tX
    for n in round37.MEMBERS:
        g_nets[f"{n}_s47"] = cnn.CNNModel.load(OUT / f"{n}_s47_fold0_G.pt")
    cnns = {"D": d_nets, "G": {**d_nets, **g_nets}, "H": {**d_nets, **f_nets}}

    lgb = joblib.load(r42.OUT / "lgb_fold0_L1.joblib")
    sets = {}
    for v in round27.VARS:
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    for name in r42.HO2:
        z = np.load(r42.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    HO3, HO4 = r44.ho3_configs(), r46.ho4_configs()
    for name in HO3:
        z = np.load(r44.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name in HO4:
        z = np.load(r46.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name, z in hsets.items():
        sets[name] = (z["X"], z["y"], z["F"])
    cfg = r38.round28_cfg()
    rows = []
    for s, (X, y, F) in sets.items():
        pl = np.clip(round27.configs(round27.predict_all(lgb, F))[cfg], 0, 1)
        Xf = X.astype(float)
        preds = {n: m.predict(Xf) for n, m in {**d_nets, **f_nets, **g_nets}.items()}
        for ck, nets in cnns.items():
            pc = np.clip(np.mean([preds[n] for n in nets], 0), 0, 1)
            for a in A_GRID:
                p = np.clip((1 - a) * pl + a * pc, 0, 1)
                rows.append({"set": s, "candidate": f"{ck}|L1|{a}", "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                             "bias": float(np.mean(p - y))})
        print("scored", s, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round47_ens.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    piv["indist_worst"] = piv[round27.VARS].max(1)
    for tag, names in [("ho2", list(r42.HO2)), ("ho3", list(HO3)), ("ho4", list(HO4)), ("ho5", list(HO5))]:
        piv[f"{tag}_mean"] = piv[names].mean(1); piv[f"{tag}_worst"] = piv[names].max(1)
    ref = "D|L1|0.9"
    ok = piv[piv["indist_worst"] <= piv.loc[ref, "indist_worst"] + 0.005]
    near = ok[ok["ho5_worst"] <= ok["ho5_worst"].min() + 0.002]
    pick = near["ho5_mean"].idxmin()
    summ = ["indist_worst", "ho2_worst", "ho3_worst", "ho4_mean", "ho4_worst", "ho5_mean", "ho5_worst"]
    print(piv[summ].sort_values("ho5_worst").round(4).to_string(), flush=True)
    print("worst ho5 set per candidate:", piv[list(HO5)].idxmax(1).to_dict(), flush=True)
    print("DECISION pick:", pick, "(reference", ref + ")", flush=True)
    (C.REPORTS / "tables" / "round47_ens_summary.json").write_text(
        json.dumps({"pick": pick, "reference": ref, "table": piv.round(5).to_dict()}, indent=1))


if __name__ == "__main__":
    main()
