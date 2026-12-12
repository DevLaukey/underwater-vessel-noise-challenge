"""Round 44: wider compound randomization (c44_r), fold-0 A/B (reports/round44_declaration.md). Evaluation only.

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r44_dr3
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
from src.analysis import r40_dr as r40
from src.analysis import r42_dr2 as r42
from src.models import cnn, round25, round27, round35, round37
from src.synth import minute_dataset

OUT = C.ARTIFACTS / "round44"
B = round25.VARIANTS["c25_b"]
A_GRID = [0.8, 0.9, 1.0]
H_SEED = C.SEED + 4444
R44_PER = 150


def c44_configs():
    rng = np.random.default_rng(C.SEED + 44)
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    out = {}
    for i in range(48):
        du = u(0, 25)
        out[f"c44_{i:02d}"] = replace(
            B, tilt_sd_db_per_decade=u(0.5, 8), ripple_db=u(0.25, 4), p_lowcut=u(0, 0.6),
            snr_db_range=(u(-25, -5), u(8, 30)), p_present=u(0.2, 0.95), p_fine=u(0.1, 0.9), p_long=u(0.05, 0.5),
            fine_max_min=u(2, 10), fine_parts=tuple(float(x) for x in rng.dirichlet([1, 1, 1])),
            p_bg_aug=u(0.2, 1), bg_tilt_sd_db_per_decade=u(1, 8), bg_gain_sd_db=u(1, 8), bg_ripple_db=u(0.5, 3),
            p_distract=u(0, 1), distract_snr_db_range=(du - 25, du))
    return out


def ho3_configs():
    rng = np.random.default_rng(C.SEED + 444)
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    out = {}
    for i in range(8):                               # c42_r's ranges
        du = u(5, 22)
        out[f"ho3_r{i}"] = replace(
            B, tilt_sd_db_per_decade=u(1, 6), ripple_db=u(0.5, 3), p_lowcut=u(0, 0.5),
            snr_db_range=(u(-20, -5), u(10, 25)), p_present=u(0.3, 0.9), p_fine=u(0.2, 0.8), p_long=u(0.1, 0.4),
            p_bg_aug=u(0.3, 1), bg_tilt_sd_db_per_decade=u(2, 6), bg_gain_sd_db=u(2, 6),
            p_distract=u(0, 0.9), distract_snr_db_range=(du - 25, du))
    out["ho3_x_chan"] = replace(B, tilt_sd_db_per_decade=7.0, ripple_db=3.5, p_lowcut=0.6)
    out["ho3_x_dist"] = replace(B, p_distract=0.95, distract_snr_db_range=(-3.0, 22.0))
    out["ho3_x_short"] = replace(B, p_fine=0.9, fine_max_min=2.5, fine_parts=(0.25, 0.25, 0.5))
    out["ho3_x_quiet_bg"] = replace(B, p_bg_aug=1.0, bg_gain_sd_db=8.0, snr_db_range=(-22.0, 8.0))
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
    r42.OUT.mkdir(parents=True, exist_ok=True)
    D, tX, ty, tp, bf, cf = round35._data()
    tr = (bf != 0) & (cf != 0)
    R40 = r42.rand_set("c40_r_parts", r38.SHIFTS, r40.R_PER, r40.R_SEED)
    R42 = r42.rand_set("c42_r", r42.c42_configs(), 150, C.SEED + 42)
    r42_out = r42.OUT
    r42.OUT = OUT                                     # c44_r is cached under round44/
    R44 = r42.rand_set("c44_r", c44_configs(), R44_PER, C.SEED + 44)
    r42.OUT = r42_out
    rr = [R40, R42, R44]
    rt = [(R["bg_fold"] != 0) & (R["clip_fold"] != 0) for R in rr]

    cnns = {"C": {n: cnn.CNNModel.load(r42.OUT / f"{n}_fold0_C.pt") for n in round37.MEMBERS}, "D": {}}
    cX = np.concatenate([tX[tr]] + [R["X"][m] for R, m in zip(rr, rt)]).astype(float)
    cy = np.concatenate([ty[tr]] + [R["y"][m] for R, m in zip(rr, rt)])
    cp = np.concatenate([tp[tr]] + [R["present"][m] for R, m in zip(rr, rt)])
    print("arm D windows", len(cy), flush=True)
    for name, kw in round37.MEMBERS.items():
        ck = OUT / f"{name}_fold0_D.pt"
        if not ck.exists():
            t0 = time.time(); cnn.CNNModel(**kw).fit(cX, cy, cp).save(ck)
            print("arm D", name, round((time.time() - t0) / 60, 1), "min", flush=True)
        cnns["D"][name] = cnn.CNNModel.load(ck)
    del cX

    lgbs = {"L1": joblib.load(r42.OUT / "lgb_fold0_L1.joblib")}
    lp = OUT / "lgb_fold0_L2.joblib"
    if lp.exists():
        lgbs["L2"] = joblib.load(lp)
    else:
        L = {v: round27.load(v) for v in round27.VARS}
        names = L[round27.VARS[0]][2]
        td = {k: np.concatenate([L[v][0][k] for v in round27.VARS]) for k in ["y", "t", "r"]}
        tF = np.concatenate([L[v][1] for v in round27.VARS])
        F = np.concatenate([tF[tr]] + [R["F"][m] for R, m in zip(rr, rt)])
        dd = {k: np.concatenate([td[k][tr]] + [R[k][m] for R, m in zip(rr, rt)]) for k in ["y", "t", "r"]}
        t0 = time.time(); lgbs["L2"] = round27.fit_all(F, dd, names); joblib.dump(lgbs["L2"], lp)
        print("L2 trained", round((time.time() - t0) / 60, 1), "min", flush=True)

    sets = {}
    for v in round27.VARS:
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    for name in r42.HO2:
        z = np.load(r42.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    HO3 = ho3_configs()
    for name, cfg in HO3.items():
        z = holdout(name, cfg); sets[name] = (z["X"], z["y"], z["F"])
    cfg = r38.round28_cfg()
    rows = []
    for s, (X, y, F) in sets.items():
        pls = {k: np.clip(round27.configs(round27.predict_all(m, F))[cfg], 0, 1) for k, m in lgbs.items()}
        pcs = {k: np.clip(np.mean([n.predict(X.astype(float)) for n in nets.values()], 0), 0, 1) for k, nets in cnns.items()}
        for ck, pc in pcs.items():
            for lk, pl in pls.items():
                for a in A_GRID:
                    p = np.clip((1 - a) * pl + a * pc, 0, 1)
                    rows.append({"set": s, "candidate": f"{ck}|{lk}|{a}", "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                                 "bias": float(np.mean(p - y))})
        print("scored", s, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round44_dr3.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    piv["indist_worst"] = piv[round27.VARS].max(1)
    for tag, names in [("ho2", list(r42.HO2)), ("ho3", list(HO3))]:
        piv[f"{tag}_mean"] = piv[names].mean(1); piv[f"{tag}_worst"] = piv[names].max(1)
    ref = "C|L1|0.9"
    ok = piv[piv["indist_worst"] <= piv.loc[ref, "indist_worst"] + 0.005]
    near = ok[ok["ho3_worst"] <= ok["ho3_worst"].min() + 0.002]
    pick = near["ho3_mean"].idxmin()
    summ = ["indist_worst", "ho2_mean", "ho2_worst", "ho3_mean", "ho3_worst"]
    print(piv[summ].sort_values("ho3_worst").round(4).to_string(), flush=True)
    print("worst ho3 set per candidate:", piv[list(HO3)].idxmax(1).to_dict(), flush=True)
    print("DECISION pick:", pick, "(reference", ref + ")", flush=True)
    (C.REPORTS / "tables" / "round44_dr3_summary.json").write_text(
        json.dumps({"pick": pick, "reference": ref, "table": piv.round(5).to_dict()}, indent=1))


if __name__ == "__main__":
    main()
