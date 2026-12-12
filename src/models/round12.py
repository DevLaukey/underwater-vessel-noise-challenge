"""Round 12: feature engineering on top of round 11 + error analysis.

Feature sets: acoustic (src/features/acoustic.py, no rawnorm) + matcher
(round11.MATCH_NAMES) [= round 11], optionally + energy decomposition
(src/features/decompose.py). Training data m11 + m11_alt; grouped regime
(SA site fold AND VTUAD hull fold held out), validated on each construction.
Out-of-fold predictions are saved for error analysis by window composition and
true share.

Run: python -m src.models.round12 cv
     python -m src.models.round12 final [--fs r11|r11+fe]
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
from src.features import acoustic, decompose
from src.inference import submission
from src.models import round11, zoo
from src.synth import dataset

OUT = C.ARTIFACTS / "round12"
SETS = round11.SETS


def load(variant, per=None):
    per = per or SETS[variant]
    if not dataset.path_for(variant, per).exists():
        from src.synth import minute_dataset
        dataset.save(minute_dataset.generate(variant, per), dataset.path_for(variant, per))
    d = dataset.load(variant, per)
    F, names = cv.feature_cache(d, C.INTERIM / f"feat_{variant}_{per}.npz")
    MF = round11.match_cache(variant, per)
    D, dnames = decompose.compute(d["X"].astype(float), MF, round11.MATCH_NAMES)
    keep = {k: d[k] for k in ["y", "present", "bg_fold", "clip_fold"]}
    return keep, F, list(names), MF, D, dnames


def assemble(F, names, MF, D, dnames, fs):
    cols = cv.select(names, exclude=("rawnorm",))
    parts, pn = [F[:, cols], MF], [names[i] for i in cols] + round11.MATCH_NAMES
    if fs == "r11+fe":
        parts.append(D); pn += dnames
    return np.column_stack(parts), pn


def composition(MF):
    f = dict(zip(round11.MATCH_NAMES, MF.T))
    v, b = f["mt_n_vessel"] > 0, f["mt_n_bg"] > 0
    return np.select([v & b, v, b], ["both", "vessel", "bg"], "none")


def cross_validate(fs_list=("r11", "r11+fe"), sets=None, train_sets=None, tag="round12"):
    sets = sets or SETS
    train_sets = train_sets or list(sets)
    data = {v: load(v, sets[v]) for v in sets}
    OUT.mkdir(parents=True, exist_ok=True)
    rows, analysis = [], {}
    for fs in fs_list:
        mats = {v: assemble(*data[v][1:], fs) for v in sets}
        names = next(iter(mats.values()))[1]
        oof = {v: np.full(len(data[v][0]["y"]), np.nan) for v in sets}
        gain = np.zeros(len(names))
        for k in range(splits.N_FOLDS):
            Xtr, ytr = [], []
            for v in train_sets:
                d = data[v][0]
                tr = (d["bg_fold"] != k) & (d["clip_fold"] != k)
                Xtr.append(mats[v][0][tr]); ytr.append(d["y"][tr])
            m = zoo.LGBMRegressor("cross_entropy").fit(np.concatenate(Xtr), np.concatenate(ytr), None, names)
            gain += m.b.feature_importance("gain")
            for v in sets:
                d = data[v][0]
                va = (d["bg_fold"] == k) & (d["clip_fold"] == k)
                oof[v][va] = m.predict(mats[v][0][va])
        for v in sets:
            d, p = data[v][0], oof[v]
            ok = np.isfinite(p)
            rep = metrics.regression_report(d["y"][ok], p[ok])
            rows.append(dict(fs=fs, validate_on=v, **rep))
            np.save(OUT / f"oof_{tag}_{fs.replace('+', 'p')}_{v}.npy", p)
            comp = composition(data[v][3])[ok]
            y, pp = d["y"][ok], p[ok]
            analysis[f"{fs}|{v}"] = {
                "by_composition": {c: dict(n=int((comp == c).sum()), rmse=round(float(np.sqrt(np.mean((pp[comp == c] - y[comp == c]) ** 2))), 4),
                                           bias=round(float(np.mean(pp[comp == c] - y[comp == c])), 4),
                                           sse_share=round(float(np.sum((pp[comp == c] - y[comp == c]) ** 2) / np.sum((pp - y) ** 2)), 3))
                                   for c in ["none", "vessel", "bg", "both"]},
                "by_true_share": {f"{a}-{b}": dict(n=int(((y >= a) & (y < b)).sum()),
                                                   rmse=round(float(np.sqrt(np.mean((pp[(y >= a) & (y < b)] - y[(y >= a) & (y < b)]) ** 2))), 4),
                                                   bias=round(float(np.mean(pp[(y >= a) & (y < b)] - y[(y >= a) & (y < b)])), 4))
                                  for a, b in [(0, 1e-9), (1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]}}
            print(f"{fs:8s} -> {v:8s} rmse {rep['rmse']:.4f} bias {rep['bias']:+.4f}", flush=True)
        imp = pd.Series(gain / gain.sum(), index=names).sort_values(ascending=False)
        analysis[f"{fs}|top_features"] = imp.head(25).round(4).to_dict()
    tab = pd.DataFrame(rows)
    piv = tab.pivot(index="fs", columns="validate_on", values="rmse"); piv["worst"] = piv.max(1)
    print(piv.round(4).to_string())
    tab.to_csv(C.REPORTS / "tables" / f"{tag}_cv.csv", index=False)
    (C.REPORTS / "tables" / f"{tag}_analysis.json").write_text(json.dumps(analysis, indent=1))
    return piv


def final(fs="r11+fe", sets=None, tag="round12"):
    sets = sets or SETS
    data = {v: load(v, sets[v]) for v in sets}
    mats = {v: assemble(*data[v][1:], fs) for v in sets}
    names = next(iter(mats.values()))[1]
    X = np.concatenate([mats[v][0] for v in sets]); y = np.concatenate([data[v][0]["y"] for v in sets])
    pres = np.concatenate([data[v][0]["present"] for v in sets])
    reg = zoo.LGBMRegressor("cross_entropy").fit(X, y, None, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(X, pres.astype(float)), 800)
    out_dir = C.ARTIFACTS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"fs": fs, "feature_names": names, "train": list(sets)}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt)
    MFt = round11.test_match_features()
    Dt, dn = decompose.compute(Xt, MFt, round11.MATCH_NAMES)
    Ft, tn = assemble(Fa, an, MFt, Dt, dn, fs)
    assert tn == names
    share, score = np.clip(reg.b.predict(Ft), 0, 1), np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / f"submission_{tag}.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    r11 = pd.read_csv(C.SUBMISSIONS / "submission_round11.csv").set_index(C.ID_COL).loc[t[C.ID_COL], C.TARGET].to_numpy()
    print("written", out, "checks", checks.get("all_passed"), "mean share", round(float(share.mean()), 3),
          "corr with round11", round(float(np.corrcoef(share, r11)[0, 1]), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["cv", "final"])
    ap.add_argument("--fs", default="r11+fe")
    a = ap.parse_args()
    for s in a.steps:
        cross_validate() if s == "cv" else final(a.fs)
