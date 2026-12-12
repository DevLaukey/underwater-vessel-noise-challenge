"""Round 46: CNN capacity / training length on round 44's data, fold-0 A/B (reports/round46_declaration.md).

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r46_cap
"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import torch

from src import config as C
from src.analysis import r38_shift as r38
from src.analysis import r40_dr as r40
from src.analysis import r42_dr2 as r42
from src.analysis import r44_dr3 as r44
from src.models import cnn, round25, round27, round35, round37
from src.synth import minute_dataset

OUT = C.ARTIFACTS / "round46"
B = round25.VARIANTS["c25_b"]
A_GRID = [0.8, 0.9, 1.0]
H_SEED = C.SEED + 4646
ARMS = {
    "E": {"w96e16x": dict(width=96, epochs=16, excess=True), "w128e16": dict(width=128, epochs=16)},
    "F": {"w128e16x": dict(width=128, epochs=16, excess=True), "w160e16": dict(width=160, epochs=16)},
}


def ho4_configs(prefix="ho4", seeds=(C.SEED + 464, C.SEED + 465)):
    out = {}
    rng = np.random.default_rng(seeds[0])
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    for i in range(6):                               # c42_r's ranges
        du = u(5, 22)
        out[f"{prefix}_a{i}"] = replace(
            B, tilt_sd_db_per_decade=u(1, 6), ripple_db=u(0.5, 3), p_lowcut=u(0, 0.5),
            snr_db_range=(u(-20, -5), u(10, 25)), p_present=u(0.3, 0.9), p_fine=u(0.2, 0.8), p_long=u(0.1, 0.4),
            p_bg_aug=u(0.3, 1), bg_tilt_sd_db_per_decade=u(2, 6), bg_gain_sd_db=u(2, 6),
            p_distract=u(0, 0.9), distract_snr_db_range=(du - 25, du))
    rng = np.random.default_rng(seeds[1])
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    for i in range(6):                               # c44_r's ranges
        du = u(0, 25)
        out[f"{prefix}_b{i}"] = replace(
            B, tilt_sd_db_per_decade=u(0.5, 8), ripple_db=u(0.25, 4), p_lowcut=u(0, 0.6),
            snr_db_range=(u(-25, -5), u(8, 30)), p_present=u(0.2, 0.95), p_fine=u(0.1, 0.9), p_long=u(0.05, 0.5),
            fine_max_min=u(2, 10), fine_parts=tuple(float(x) for x in rng.dirichlet([1, 1, 1])),
            p_bg_aug=u(0.2, 1), bg_tilt_sd_db_per_decade=u(1, 8), bg_gain_sd_db=u(1, 8), bg_ripple_db=u(0.5, 3),
            p_distract=u(0, 1), distract_snr_db_range=(du - 25, du))
    return out


def holdout(name, cfg):
    p = OUT / f"win_{name}.npz"
    if not p.exists():
        d = minute_dataset.generate(name, r38.PER, seed=H_SEED, blocks=[(0, 0)], cfg=cfg)
        np.savez(p, X=d["X"], y=d["y"], F=r42._features(d["X"]))
        print("generated holdout", name, "mean", round(float(d["y"].mean()), 3), flush=True)
    return np.load(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    HO4 = ho4_configs()
    hsets = {name: holdout(name, cfg) for name, cfg in HO4.items()}   # cheap; done first so a crash shows early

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

    cnns = {"D": {n: cnn.CNNModel.load(r44.OUT / f"{n}_fold0_D.pt") for n in round37.MEMBERS}}
    cX = np.concatenate([tX[tr]] + [R["X"][m] for R, m in zip(rr, rt)]).astype(float)
    cy = np.concatenate([ty[tr]] + [R["y"][m] for R, m in zip(rr, rt)])
    cp = np.concatenate([tp[tr]] + [R["present"][m] for R, m in zip(rr, rt)])
    del tX
    print("fold-0 CNN windows", len(cy), flush=True)
    for arm, members in ARMS.items():
        nets = {}
        try:
            for name, kw in members.items():
                ck = OUT / f"{name}_fold0_{arm}.pt"
                if not ck.exists():
                    t0 = time.time(); cnn.CNNModel(**kw).fit(cX, cy, cp).save(ck)
                    print("arm", arm, name, round((time.time() - t0) / 60, 1), "min", flush=True)
                nets[name] = cnn.CNNModel.load(ck)
            cnns[arm] = nets
        except torch.cuda.OutOfMemoryError:
            print("arm", arm, "dropped: GPU out of memory (declared fallback)", flush=True)
            torch.cuda.empty_cache()
    del cX

    lgb = joblib.load(r42.OUT / "lgb_fold0_L1.joblib")
    sets = {}
    for v in round27.VARS:
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    for name in r42.HO2:
        z = np.load(r42.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    HO3 = r44.ho3_configs()
    for name in HO3:
        z = np.load(r44.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name, z in hsets.items():
        sets[name] = (z["X"], z["y"], z["F"])
    cfg = r38.round28_cfg()
    rows = []
    for s, (X, y, F) in sets.items():
        pl = np.clip(round27.configs(round27.predict_all(lgb, F))[cfg], 0, 1)
        for ck, nets in cnns.items():
            pc = np.clip(np.mean([n.predict(X.astype(float)) for n in nets.values()], 0), 0, 1)
            for a in A_GRID:
                p = np.clip((1 - a) * pl + a * pc, 0, 1)
                rows.append({"set": s, "candidate": f"{ck}|L1|{a}", "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                             "bias": float(np.mean(p - y))})
        print("scored", s, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round46_cap.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    piv["indist_worst"] = piv[round27.VARS].max(1)
    for tag, names in [("ho2", list(r42.HO2)), ("ho3", list(HO3)), ("ho4", list(HO4))]:
        piv[f"{tag}_mean"] = piv[names].mean(1); piv[f"{tag}_worst"] = piv[names].max(1)
    ref = "D|L1|0.9"
    ok = piv[piv["indist_worst"] <= piv.loc[ref, "indist_worst"] + 0.005]
    near = ok[ok["ho4_worst"] <= ok["ho4_worst"].min() + 0.002]
    pick = near["ho4_mean"].idxmin()
    summ = ["indist_worst", "ho2_mean", "ho2_worst", "ho3_mean", "ho3_worst", "ho4_mean", "ho4_worst"]
    print(piv[summ].sort_values("ho4_worst").round(4).to_string(), flush=True)
    print("worst ho4 set per candidate:", piv[list(HO4)].idxmax(1).to_dict(), flush=True)
    print("DECISION pick:", pick, "(reference", ref + ")", flush=True)
    (C.REPORTS / "tables" / "round46_cap_summary.json").write_text(
        json.dumps({"pick": pick, "reference": ref, "table": piv.round(5).to_dict()}, indent=1))


if __name__ == "__main__":
    main()
