"""Round 27: compliant, more data + auxiliary decomposition targets (no new simulator settings).

Same declared variants as round 25 (reports/round25_declaration.md), 6,000 windows per block
(150k per variant, 3x round 26). Features: acoustic (minus rawnorm) + excess (round 26).
Per grouped fold, trained on the c25_a + c25_b mix (candidate c25_ab):
  direct   LightGBM on the share (round 26 model)
  big      direct with lr 0.03, 2,000 rounds, 127 leaves
  prod     total-added share model t = (V + D) / M  x  counted-fraction model r = V / (V + D)
           (r trained on windows with an addition, weighted by t)
Blends of {direct or big} with prod at w in {0, .25, .5, .75, 1}. Selection rule, fixed in advance:
lowest worst-case grouped RMSE over c25_a / c25_b. `final` refits the selected config on all data.

Run: python -m src.models.round27 data cv final
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config as C
from src.data import io
from src.evaluation import cv, splits
from src.features import acoustic, excess
from src.inference import submission
from src.models import round25, zoo  # noqa: F401  (round25 registers the declared variants)
from src.synth import dataset, minute_dataset

PER = 6000
VARS = ["c25_a", "c25_b"]
OUT = C.ARTIFACTS / "round27"
BIG = dict(learning_rate=0.03, num_leaves=127)
WS = [0.0, 0.25, 0.5, 0.75, 1.0]


def load(v):
    p = dataset.path_for(v, PER)
    pp = C.INTERIM / f"parts_{v}_{PER}.npy"
    if not p.exists():
        d = minute_dataset.generate(v, PER, with_parts=True)
        np.save(pp, d.pop("parts")); dataset.save(d, p)
        print("generated", v, d["X"].shape, flush=True)
    d = dataset.load(v, PER); parts = np.load(pp)            # (n, 3, 15): B, D, V per minute
    F, names = cv.feature_cache(d, C.INTERIM / f"feat_{v}_{PER}.npz")
    xp = C.INTERIM / f"xs_{v}_{PER}.npy"
    if xp.exists():
        XS = np.load(xp)
    else:
        X = d["X"]
        res = Parallel(n_jobs=10)(delayed(excess.compute)(X[i:i + 3000]) for i in range(0, len(X), 3000))
        XS = np.concatenate([r[0] for r in res]); np.save(xp, XS)
    cols = cv.select(names, exclude=("rawnorm",))
    Bs, Ds, Vs = parts[:, 0].sum(1), parts[:, 1].sum(1), parts[:, 2].sum(1)
    tot = Bs + Ds + Vs
    keep = dict(y=d["y"], present=d["present"], bg_fold=d["bg_fold"], clip_fold=d["clip_fold"],
                t=(Ds + Vs) / tot, r=np.where(Ds + Vs > 0, Vs / np.maximum(Ds + Vs, 1e-300), 0.0))
    assert np.allclose(keep["y"], Vs / tot, atol=1e-4), "parts do not reproduce the target"
    return keep, np.column_stack([F[:, cols], XS]).astype(np.float32), [names[i] for i in cols] + excess.NAMES


def fit_all(F, d, names):
    m = {"direct": zoo.LGBMRegressor("cross_entropy").fit(F, d["y"], None, names),
         "big": zoo.LGBMRegressor("cross_entropy", rounds=2000, **BIG).fit(F, d["y"], None, names),
         "t": zoo.LGBMRegressor("cross_entropy").fit(F, d["t"], None, names)}
    a = d["t"] > 1e-4
    m["r"] = lgb.train({**zoo.LGB_BASE, "objective": "cross_entropy"},
                       lgb.Dataset(F[a], d["r"][a], weight=d["t"][a] / d["t"][a].mean()), 800)
    return m


def predict_all(m, F):
    p = {"direct": m["direct"].predict(F), "big": m["big"].predict(F)}
    p["prod"] = np.clip(m["t"].predict(F) * np.clip(m["r"].predict(F), 0, 1), 0, 1)
    return p


def configs(p):
    out = {}
    for base in ["direct", "big"]:
        for w in WS:
            out[f"{base}|w{w}"] = (1 - w) * p[base] + w * p["prod"]
    return out


def cross_validate():
    L = {v: load(v) for v in VARS}
    names = L[VARS[0]][2]
    td = {k: np.concatenate([L[v][0][k] for v in VARS]) for k in L[VARS[0]][0]}
    tF = np.concatenate([L[v][1] for v in VARS])
    oof = {v: {} for v in VARS}
    for k in range(splits.N_FOLDS):
        tr = (td["bg_fold"] != k) & (td["clip_fold"] != k)
        m = fit_all(tF[tr], {kk: vv[tr] for kk, vv in td.items()}, names)
        for v in VARS:
            va = (L[v][0]["bg_fold"] == k) & (L[v][0]["clip_fold"] == k)
            for c, pv in configs(predict_all(m, L[v][1][va])).items():
                oof[v].setdefault(c, np.full(len(L[v][0]["y"]), np.nan))[va] = pv
        print("fold", k, "done", flush=True)
    rows = []
    for c in oof[VARS[0]]:
        r = {"config": c}
        for v in VARS:
            ok = np.isfinite(oof[v][c]); e = oof[v][c][ok] - L[v][0]["y"][ok]
            r[v] = float(np.sqrt(np.mean(e ** 2)))
        r["worst"] = max(r[v] for v in VARS); rows.append(r)
    tab = pd.DataFrame(rows).sort_values("worst")
    print(tab.round(4).to_string(index=False), flush=True)
    tab.to_csv(C.REPORTS / "tables" / "round27_cv.csv", index=False)
    return tab.iloc[0]["config"]


def final(config=None):
    if config is None:
        config = pd.read_csv(C.REPORTS / "tables" / "round27_cv.csv").sort_values("worst").iloc[0]["config"]
    L = {v: load(v) for v in VARS}
    names = L[VARS[0]][2]
    td = {k: np.concatenate([L[v][0][k] for v in VARS]) for k in L[VARS[0]][0]}
    tF = np.concatenate([L[v][1] for v in VARS])
    m = fit_all(tF, td, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(tF, td["present"].astype(float)), 800)
    OUT.mkdir(parents=True, exist_ok=True)
    for k in ["direct", "big", "t"]:
        m[k].b.save_model(str(OUT / f"{k}_lgb.txt"))
    m["r"].save_model(str(OUT / "r_lgb.txt")); clf.save_model(str(OUT / "presence_lgb.txt"))
    (OUT / "config.json").write_text(json.dumps({"config": config, "train": VARS, "per_block": PER, "feature_names": names}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    cols = cv.select(an, exclude=("rawnorm",))
    assert [an[i] for i in cols] + excess.NAMES == names
    Ft = np.column_stack([Fa[:, cols], XSt]).astype(np.float32)
    share = np.clip(configs(predict_all(m, Ft))[config], 0, 1)
    score = np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round27.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r26 = pd.read_csv(C.SUBMISSIONS / "submission_round26_c25_ab.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, "config", config, "checks", checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r26", round(float(np.corrcoef(share, r26)[0, 1]), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("steps", nargs="+", choices=["data", "cv", "final"])
    for s in ap.parse_args().steps:
        {"data": lambda: [load(v) for v in VARS], "cv": cross_validate, "final": final}[s]()
