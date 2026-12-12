"""Round 26: compliant, round 25 data + excess-shape features (src/features/excess.py).

Same declared variants as round 25 (reports/round25_declaration.md), same grouped CV and candidates.
Feature set: acoustic (minus rawnorm) + excess. A/B against round 25's acoustic-only CV.

Run: python -m src.models.round26 cv final_all
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.data import io
from src.evaluation import cv, metrics, splits
from src.features import acoustic, excess
from src.inference import submission
from src.models import round8, round25, zoo
from src.synth import dataset

SETS, CANDIDATES = round25.SETS, round25.CANDIDATES


def load(v):
    d, F, names = round8.load(v, SETS)
    path = C.INTERIM / f"xs_{v}_{SETS[v]}.npy"
    if path.exists():
        XS = np.load(path)
    else:
        X = dataset.load(v, SETS[v])["X"]
        from joblib import Parallel, delayed
        parts = Parallel(n_jobs=10)(delayed(excess.compute)(X[i:i + 2000]) for i in range(0, len(X), 2000))
        XS = np.concatenate([p[0] for p in parts]); np.save(path, XS)
    cols = cv.select(names, exclude=("rawnorm",))
    return d, np.column_stack([F[:, cols], XS]), [names[i] for i in cols] + excess.NAMES


def cross_validate(tag="round26"):
    L = {v: load(v) for v in SETS}
    rows = []
    for cand, tsets in CANDIDATES.items():
        td = {k: np.concatenate([L[v][0][k] for v in tsets]) for k in ["y", "bg_fold", "clip_fold"]}
        tF = np.concatenate([L[v][1] for v in tsets])
        oof = {v: np.full(len(L[v][0]["y"]), np.nan) for v in SETS}
        for k in range(splits.N_FOLDS):
            tr = (td["bg_fold"] != k) & (td["clip_fold"] != k)
            m = zoo.LGBMRegressor("cross_entropy").fit(tF[tr], td["y"][tr])
            for v in SETS:
                va = (L[v][0]["bg_fold"] == k) & (L[v][0]["clip_fold"] == k)
                oof[v][va] = m.predict(L[v][1][va])
        for v in SETS:
            ok = np.isfinite(oof[v]); rep = metrics.regression_report(L[v][0]["y"][ok], oof[v][ok])
            rows.append({"candidate": cand, "validate_on": v, **rep})
            print(f"{cand:8s} -> {v:6s} rmse {rep['rmse']:.4f} bias {rep['bias']:+.3f}", flush=True)
    tab = pd.DataFrame(rows); piv = tab.pivot(index="candidate", columns="validate_on", values="rmse")
    piv["worst"] = piv.max(1); print(piv.round(4).to_string())
    tab.to_csv(C.REPORTS / "tables" / f"{tag}_cv.csv", index=False)


def final(cand, tag):
    parts = [load(v) for v in CANDIDATES[cand]]
    F = np.concatenate([p[1] for p in parts]); names = parts[0][2]
    y = np.concatenate([p[0]["y"] for p in parts]); pres = np.concatenate([p[0]["present"] for p in parts])
    reg = zoo.LGBMRegressor("cross_entropy").fit(F, y, pres, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(F, pres.astype(float)), 800)
    out_dir = C.ARTIFACTS / tag; out_dir.mkdir(parents=True, exist_ok=True)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"candidate": cand, "feature_names": names}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); XSt, _ = excess.compute(Xt)
    cols = cv.select(an, exclude=("rawnorm",))
    assert [an[i] for i in cols] + excess.NAMES == names
    Ft = np.column_stack([Fa[:, cols], XSt])
    share, score = np.clip(reg.b.predict(Ft), 0, 1), np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / f"submission_{tag}.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r25 = pd.read_csv(C.SUBMISSIONS / f"submission_round25_{cand}.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET]
    print("written", out, checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r25", round(float(np.corrcoef(share, r25)[0, 1]), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("steps", nargs="+", choices=["cv", "final_all"])
    for s in ap.parse_args().steps:
        if s == "cv":
            cross_validate()
        else:
            for c in CANDIDATES:
                final(c, f"round26_{c}")
