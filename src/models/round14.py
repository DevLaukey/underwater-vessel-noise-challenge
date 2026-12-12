"""Round 14: matcher v3 (joint excerpt fit) features, A/B against round-11 features.

A/B on identical data: train on m11 + m13, validate on each (grouped regime),
features r11 (acoustic + matcher v1) with and without the v3 features. If v3
helps, the final model is trained on all four constructions.

Run: python -m src.models.round14 data ab
     python -m src.models.round14 data_all final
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
from src.models import matcher_v3, round12
from src.synth import dataset

_LIB = None
SETS_AB = {"m11": 2000, "m13": 2000}
SETS_ALL = {"m11": 2000, "m11_alt": 2000, "m13": 2000, "m13_alt": 2000}


def _chunk(X):
    global _LIB
    if _LIB is None:
        from src.models import round9_match
        _LIB = round9_match.Library()
    return [matcher_v3.features(W, _LIB) for W in X]


def v3_features(X, n_jobs=11, chunk=250):
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(X[i:i + chunk]) for i in range(0, len(X), chunk))
    return np.array([r for p in parts for r in p], float)


def v3_cache(variant, per=2000):
    path = C.INTERIM / f"v3_feat_{variant}_{per}{matcher_v3.SUFFIX}.npy"
    if not path.exists():
        np.save(path, v3_features(dataset.load(variant, per)["X"].astype(float)))
    return np.load(path)


def v3_test():
    path = C.INTERIM / f"v3_feat_test{matcher_v3.SUFFIX}.npy"
    if not path.exists():
        np.save(path, v3_features(io.table_to_cube(io.load_test())))
    return np.load(path)


def install():
    """round12.load also returns v3 features; fs 'r11+v3' appends them in assemble."""
    base_load, base_assemble = round12.load, round12.assemble

    def load(variant, per=None):
        keep, F, names, MF, D, dn = base_load(variant, per)
        return keep, F, names, MF, (D, v3_cache(variant, per or 2000)), dn

    def assemble(F, names, MF, D, dn, fs):
        D0, V3 = D if isinstance(D, tuple) else (D, None)
        X, n = base_assemble(F, names, MF, D0, dn, "r11")
        if fs == "r11+v3":
            X, n = np.c_[X, V3], n + matcher_v3.FEATURE_NAMES
        return X, n
    round12.load, round12.assemble = load, assemble


def final():
    from src.features import acoustic, decompose
    from src.inference import submission
    from src.models import round11, zoo
    install()
    data = {v: round12.load(v, SETS_ALL[v]) for v in SETS_ALL}
    mats = {v: round12.assemble(*data[v][1:], "r11+v3") for v in SETS_ALL}
    names = mats["m11"][1]
    X = np.concatenate([mats[v][0] for v in SETS_ALL]); y = np.concatenate([data[v][0]["y"] for v in SETS_ALL])
    pres = np.concatenate([data[v][0]["present"] for v in SETS_ALL])
    reg = zoo.LGBMRegressor("cross_entropy").fit(X, y, None, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(X, pres.astype(float)), 800)
    out_dir = C.ARTIFACTS / "round14"
    out_dir.mkdir(parents=True, exist_ok=True)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"feature_names": names, "train": list(SETS_ALL)}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); MFt = round11.test_match_features()
    Dt, dn = decompose.compute(Xt, MFt, round11.MATCH_NAMES)
    Ft, tn = round12.assemble(Fa, an, MFt, (Dt, v3_test()), dn, "r11+v3")
    assert tn == names
    share, score = np.clip(reg.b.predict(Ft), 0, 1), np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round14.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    prev = pd.read_csv(C.SUBMISSIONS / "submission_round13.csv").set_index("ID").loc[t[C.ID_COL], C.TARGET].to_numpy()
    print("written", out, checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r13", round(float(np.corrcoef(share, prev)[0, 1]), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "ab", "data_all", "final"])
    a = ap.parse_args()
    for s in a.steps:
        if s == "data":
            v3_test(); print("ready test", flush=True)
            for v in SETS_AB:
                v3_cache(v); print("ready", v, flush=True)
        elif s == "ab":
            install()
            piv = round12.cross_validate(("r11", "r11+v3"), SETS_AB, list(SETS_AB), "round14_ab")
            print(piv.round(4).to_string(), flush=True)
        elif s == "data_all":
            for v in ("m11_alt", "m13_alt"):
                v3_cache(v); print("ready", v, flush=True)
        else:
            final()
