"""Round 49: trajectory randomization (c49_r), fold-0 A/B (reports/round49_declaration.md). Evaluation only.

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r49_traj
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
from src.analysis import r44_dr3 as r44
from src.analysis import r46_cap as r46
from src.analysis import r47_ens as r47
from src.models import cnn, round27, round35, round37
from src.synth import minute_dataset

OUT = C.ARTIFACTS / "round49"
B = r44.B
A_GRID = [0.8, 0.9, 1.0]
H_SEED = C.SEED + 4949
R49_PER = 150


def _c44_draw(rng):
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    du = u(0, 25)
    return dict(
        tilt_sd_db_per_decade=u(0.5, 8), ripple_db=u(0.25, 4), p_lowcut=u(0, 0.6),
        snr_db_range=(u(-25, -5), u(8, 30)), p_present=u(0.2, 0.95), p_fine=u(0.1, 0.9), p_long=u(0.05, 0.5),
        fine_max_min=u(2, 10), fine_parts=tuple(float(x) for x in rng.dirichlet([1, 1, 1])),
        p_bg_aug=u(0.2, 1), bg_tilt_sd_db_per_decade=u(1, 8), bg_gain_sd_db=u(1, 8), bg_ripple_db=u(0.5, 3),
        p_distract=u(0, 1), distract_snr_db_range=(du - 25, du))


def _traj_draw(rng):
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    return dict(
        p_split=u(0, 0.6), max_block_min=int(rng.integers(3, 13)), long_range=(int(rng.integers(4, 10)), 15),
        p_edge=u(0, 0.4), ramp_db_sd=u(0, 10), jitter_db_sd=u(0, 3), fine_min_min=u(0.25, 1.5))


def _c49(rng):
    kw = _c44_draw(rng)
    kw.update(_traj_draw(rng))
    return replace(B, **kw)


def c49_configs():
    rng = np.random.default_rng(C.SEED + 49)
    return {f"c49_{i:02d}": _c49(rng) for i in range(48)}


def ho6_configs():
    a = r46.ho4_configs("ho6", (C.SEED + 494, C.SEED + 495))
    out = {k: v for k, v in a.items() if k[-1] in "0123"}          # 4 from c42_r's, 4 from c44_r's ranges
    rng = np.random.default_rng(C.SEED + 496)
    for i in range(4):
        out[f"ho6_c{i}"] = _c49(rng)
    return out


def holdout(name, cfg):
    p = OUT / f"win_{name}.npz"
    if not p.exists():
        d = minute_dataset.generate(name, r38.PER, seed=H_SEED, blocks=[(0, 0)], cfg=cfg)
        np.savez(p, X=d["X"], y=d["y"], F=r42._features(d["X"]))
        print("generated holdout", name, "mean", round(float(d["y"].mean()), 3), flush=True)
    return np.load(p)


def load_sets():
    R40 = r42.rand_set("c40_r_parts", r38.SHIFTS, r40.R_PER, r40.R_SEED)
    R42 = r42.rand_set("c42_r", r42.c42_configs(), 150, C.SEED + 42)
    r42_out = r42.OUT
    try:
        r42.OUT = r44.OUT
        R44 = r42.rand_set("c44_r", r44.c44_configs(), r44.R44_PER, C.SEED + 44)
        OUT.mkdir(parents=True, exist_ok=True)
        r42.OUT = OUT
        R49 = r42.rand_set("c49_r", c49_configs(), R49_PER, C.SEED + 49)
    finally:
        r42.OUT = r42_out
    return R40, R42, R44, R49


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    HO6 = ho6_configs()
    hsets = {name: holdout(name, cfg) for name, cfg in HO6.items()}

    D, tX, ty, tp, bf, cf = round35._data()
    tr = (bf != 0) & (cf != 0)
    rr = list(load_sets())
    rt = [(R["bg_fold"] != 0) & (R["clip_fold"] != 0) for R in rr]

    todo = [n for n in round37.MEMBERS if not (OUT / f"{n}_fold0_J.pt").exists()]
    if todo:
        cX = np.concatenate([tX[tr]] + [R["X"][m] for R, m in zip(rr, rt)]).astype(float)
        cy = np.concatenate([ty[tr]] + [R["y"][m] for R, m in zip(rr, rt)])
        cp = np.concatenate([tp[tr]] + [R["present"][m] for R, m in zip(rr, rt)])
        print("arm J windows", len(cy), flush=True)
        for name in todo:
            t0 = time.time()
            cnn.CNNModel(**round37.MEMBERS[name]).fit(cX, cy, cp).save(OUT / f"{name}_fold0_J.pt")
            print("arm J", name, round((time.time() - t0) / 60, 1), "min", flush=True)
        del cX
    del tX, rr

    d_nets = {n: cnn.CNNModel.load(r44.OUT / f"{n}_fold0_D.pt") for n in round37.MEMBERS}
    g_nets = {f"{n}_s47": cnn.CNNModel.load(r47.OUT / f"{n}_s47_fold0_G.pt") for n in round37.MEMBERS}
    j_nets = {f"{n}_J": cnn.CNNModel.load(OUT / f"{n}_fold0_J.pt") for n in round37.MEMBERS}
    cnns = {"D": d_nets, "G": {**d_nets, **g_nets}, "J": j_nets, "DJ": {**d_nets, **j_nets},
            "GJ": {**d_nets, **g_nets, **j_nets}}

    lgb = joblib.load(r42.OUT / "lgb_fold0_L1.joblib")
    sets = {}
    for v in round27.VARS:
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    del D
    groups = {"ho2": list(r42.HO2), "ho3": list(r44.ho3_configs()), "ho4": list(r46.ho4_configs()),
              "ho5": list(r46.ho4_configs("ho5", (C.SEED + 474, C.SEED + 475))), "ho6": list(HO6)}
    src = {"ho2": r42.OUT, "ho3": r44.OUT, "ho4": r46.OUT, "ho5": r47.OUT}
    for g, d in src.items():
        for name in groups[g]:
            z = np.load(d / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name, z in hsets.items():
        sets[name] = (z["X"], z["y"], z["F"])
    cfg = r38.round28_cfg()
    rows = []
    all_nets = {**d_nets, **g_nets, **j_nets}
    for s, (X, y, F) in sets.items():
        pl = np.clip(round27.configs(round27.predict_all(lgb, F))[cfg], 0, 1)
        Xf = X.astype(float)
        preds = {n: m.predict(Xf) for n, m in all_nets.items()}
        for ck, nets in cnns.items():
            pc = np.clip(np.mean([preds[n] for n in nets], 0), 0, 1)
            for a in A_GRID:
                p = np.clip((1 - a) * pl + a * pc, 0, 1)
                rows.append({"set": s, "candidate": f"{ck}|L1|{a}", "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                             "bias": float(np.mean(p - y))})
        print("scored", s, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round49_traj.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    piv["indist_worst"] = piv[round27.VARS].max(1)
    for tag, names in groups.items():
        piv[f"{tag}_mean"] = piv[names].mean(1); piv[f"{tag}_worst"] = piv[names].max(1)
    ref = "G|L1|0.9"
    ok = piv[piv["indist_worst"] <= piv.loc[ref, "indist_worst"] + 0.005]
    near = ok[ok["ho6_worst"] <= ok["ho6_worst"].min() + 0.002]
    pick = near["ho6_mean"].idxmin()
    summ = ["indist_worst", "ho2_worst", "ho3_worst", "ho4_worst", "ho5_mean", "ho5_worst", "ho6_mean", "ho6_worst"]
    print(piv[summ].sort_values("ho6_worst").round(4).to_string(), flush=True)
    print("worst ho6 set per candidate:", piv[list(HO6)].idxmax(1).to_dict(), flush=True)
    print("DECISION pick:", pick, "(reference", ref + ")", flush=True)
    (C.REPORTS / "tables" / "round49_traj_summary.json").write_text(
        json.dumps({"pick": pick, "reference": ref, "table": piv.round(5).to_dict()}, indent=1))


if __name__ == "__main__":
    main()
