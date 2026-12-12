"""Round 42: compound domain randomization (CNN and LightGBM) + blend weight, fold-0 A/B
(reports/round42_declaration.md). Evaluation only.

Run on the GPU: .venv-gpu/Scripts/python -u -m src.analysis.r42_dr2
"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config as C
from src.analysis import r38_shift as r38
from src.analysis import r40_dr as r40
from src.evaluation import cv
from src.features import acoustic, excess
from src.models import cnn, round25, round27, round35, round37
from src.synth import minute_dataset

OUT = C.ARTIFACTS / "round42"
B = round25.VARIANTS["c25_b"]
A_GRID = [0.7, 0.8, 0.9, 1.0]
H_SEED = C.SEED + 4242


def c42_configs():
    rng = np.random.default_rng(C.SEED + 42)
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    out = {}
    for i in range(24):
        du = u(5, 22)
        out[f"c42_{i:02d}"] = replace(
            B, tilt_sd_db_per_decade=u(1, 6), ripple_db=u(0.5, 3), p_lowcut=u(0, 0.5),
            snr_db_range=(u(-20, -5), u(10, 25)), p_present=u(0.3, 0.9), p_fine=u(0.2, 0.8), p_long=u(0.1, 0.4),
            p_bg_aug=u(0.3, 1), bg_tilt_sd_db_per_decade=u(2, 6), bg_gain_sd_db=u(2, 6),
            p_distract=u(0, 0.9), distract_snr_db_range=(du - 25, du))
    return out


HO2 = {
    "ho2_dist_loud": replace(B, p_distract=0.9, distract_snr_db_range=(0.0, 22.0), snr_db_range=(-5.0, 25.0)),
    "ho2_chan_faint": replace(B, tilt_sd_db_per_decade=5.0, ripple_db=2.5, p_lowcut=0.4, snr_db_range=(-20.0, 10.0)),
    "ho2_bg_dist": replace(B, p_bg_aug=1.0, bg_tilt_sd_db_per_decade=6.0, bg_gain_sd_db=6.0, p_distract=0.7,
                           distract_snr_db_range=(-5.0, 20.0)),
    "ho2_a_mixed": replace(round25.VARIANTS["c25_a"], tilt_sd_db_per_decade=4.0, snr_db_range=(-15.0, 25.0),
                           p_fine=0.3, p_present=0.85),
    "ho2_present_lo_chan": replace(B, p_present=0.4, tilt_sd_db_per_decade=5.5, ripple_db=2.75, p_distract=0.5),
    "ho2_blocks_dist": replace(B, p_fine=0.2, p_long=0.4, p_distract=0.8, distract_snr_db_range=(-10.0, 18.0)),
}


def _features(X):
    res = Parallel(n_jobs=10)(delayed(lambda x: (acoustic.compute(x), excess.compute(x)[0]))(X[i:i + 3000])
                              for i in range(0, len(X), 3000))
    names = res[0][0][1]; cols = cv.select(names, exclude=("rawnorm",))
    return np.concatenate([np.column_stack([r[0][0][:, cols], r[1]]) for r in res]).astype(np.float32)


def rand_set(tag, cfgs, per, seed):
    """Randomized set with LightGBM features and auxiliary targets t, r."""
    p = OUT / f"{tag}.npz"
    if p.exists():
        return dict(np.load(p))
    parts = []
    for name, cfg in cfgs.items():
        d = minute_dataset.generate(name, per, seed=seed, cfg=cfg, with_parts=True)
        pa = d.pop("parts"); Bs, Ds, Vs = pa[:, 0].sum(1), pa[:, 1].sum(1), pa[:, 2].sum(1); tot = Bs + Ds + Vs
        parts.append({**{k: d[k] for k in ["X", "y", "present", "bg_fold", "clip_fold"]},
                      "t": (Ds + Vs) / tot, "r": np.where(Ds + Vs > 0, Vs / np.maximum(Ds + Vs, 1e-300), 0.0)})
        print("generated", tag, name, flush=True)
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    d["F"] = _features(d["X"])
    np.savez(p, **d)
    return d


def holdout(name, cfg):
    p = OUT / f"win_{name}.npz"
    if not p.exists():
        d = minute_dataset.generate(name, r38.PER, seed=H_SEED, blocks=[(0, 0)], cfg=cfg)
        np.savez(p, X=d["X"], y=d["y"], F=_features(d["X"]))
        print("generated holdout", name, "mean", round(float(d["y"].mean()), 3), flush=True)
    return np.load(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D, tX, ty, tp, bf, cf = round35._data()
    tr = (bf != 0) & (cf != 0)
    R40 = rand_set("c40_r_parts", r38.SHIFTS, r40.R_PER, r40.R_SEED)
    assert np.allclose(R40["y"], r40.c40_r()["y"]), "c40_r regeneration differs"
    R42 = rand_set("c42_r", c42_configs(), 150, C.SEED + 42)
    rr = [R40, R42]
    rt = [(R["bg_fold"] != 0) & (R["clip_fold"] != 0) for R in rr]

    # CNN arm C
    cnns = {"B": {n: cnn.CNNModel.load(r40.OUT / f"{n}_fold0_B.pt") for n in round37.MEMBERS}, "C": {}}
    cX = np.concatenate([tX[tr]] + [R["X"][m] for R, m in zip(rr, rt)]).astype(float)
    cy = np.concatenate([ty[tr]] + [R["y"][m] for R, m in zip(rr, rt)])
    cp = np.concatenate([tp[tr]] + [R["present"][m] for R, m in zip(rr, rt)])
    print("arm C windows", len(cy), flush=True)
    for name, kw in round37.MEMBERS.items():
        ck = OUT / f"{name}_fold0_C.pt"
        if not ck.exists():
            t0 = time.time(); cnn.CNNModel(**kw).fit(cX, cy, cp).save(ck)
            print("arm C", name, round((time.time() - t0) / 60, 1), "min", flush=True)
        cnns["C"][name] = cnn.CNNModel.load(ck)
    del cX

    # LightGBM arm L1
    lgbs = {"L0": joblib.load(r38.OUT / "lgb_fold0.joblib")}
    lp = OUT / "lgb_fold0_L1.joblib"
    if lp.exists():
        lgbs["L1"] = joblib.load(lp)
    else:
        L = {v: round27.load(v) for v in round27.VARS}
        names = L[round27.VARS[0]][2]
        td = {k: np.concatenate([L[v][0][k] for v in round27.VARS]) for k in ["y", "t", "r"]}
        tF = np.concatenate([L[v][1] for v in round27.VARS])
        F = np.concatenate([tF[tr]] + [R["F"][m] for R, m in zip(rr, rt)])
        dd = {k: np.concatenate([td[k][tr]] + [R[k][m] for R, m in zip(rr, rt)]) for k in ["y", "t", "r"]}
        t0 = time.time(); lgbs["L1"] = round27.fit_all(F, dd, names); joblib.dump(lgbs["L1"], lp)
        print("L1 trained", round((time.time() - t0) / 60, 1), "min", flush=True)

    sets = {}
    for v in round27.VARS:
        L = round27.load(v); va = (L[0]["bg_fold"] == 0) & (L[0]["clip_fold"] == 0)
        sets[v] = (D[v]["X"][va], L[0]["y"][va], L[1][va])
    for name in r38.SHIFTS:
        z = np.load(r38.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name in r40.HOLDOUT:
        z = np.load(r40.OUT / f"win_{name}.npz"); sets[name] = (z["X"], z["y"], z["F"])
    for name, cfg in HO2.items():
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
    tab.to_csv(C.REPORTS / "tables" / "round42_dr2.csv", index=False)
    piv = tab.pivot(index="candidate", columns="set", values="rmse")
    piv["indist_worst"] = piv[round27.VARS].max(1)
    for tag, names in [("r38", list(r38.SHIFTS)), ("ho", list(r40.HOLDOUT)), ("ho2", list(HO2))]:
        piv[f"{tag}_mean"] = piv[names].mean(1); piv[f"{tag}_worst"] = piv[names].max(1)
    ref = "B|L0|0.8"
    ok = piv[piv["indist_worst"] <= piv.loc[ref, "indist_worst"] + 0.005]
    near = ok[ok["ho2_worst"] <= ok["ho2_worst"].min() + 0.002]
    pick = near["ho2_mean"].idxmin()
    summ = ["indist_worst", "r38_mean", "r38_worst", "ho_mean", "ho_worst", "ho2_mean", "ho2_worst"]
    print(piv[summ].sort_values("ho2_worst").round(4).to_string(), flush=True)
    print("DECISION pick:", pick, "(reference", ref + ")", flush=True)
    (C.REPORTS / "tables" / "round42_dr2_summary.json").write_text(
        json.dumps({"pick": pick, "reference": ref, "table": piv.round(5).to_dict()}, indent=1))


if __name__ == "__main__":
    main()
