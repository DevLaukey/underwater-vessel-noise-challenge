"""Round 21: exact excerpt recovery features (src/models/exact_v4.py) on top of round 19.

x4 features cost about 6 s per window, so they are computed for a fixed random subset of each
training set (N_SUB windows); both A/B arms use that same subset and the same grouped folds.

  V3_CHAN_DEG=3 python -m src.models.round21 data ab
  V3_CHAN_DEG=3 python -m src.models.round21 final     -> submissions/submission_round21.csv
  V3_CHAN_DEG=3 R21_FULL=1 R21_NEXTRA=6000 python -m src.models.round21 data_extra full_ab final
      (all windows, x4 on subset + N_EXTRA more per set, NaN elsewhere)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4, matcher_v3, round12, round16
from src.synth import dataset

assert matcher_v3.CHAN_DEG == 3, "run with V3_CHAN_DEG=3 (round 19 matcher)"
SETS = {"m19": 2000, "m19_alt": 2000}
N_SUB = int(os.environ.get("R21_NSUB", "6000"))
TAG = "round21"
round16.ETRAIN.clear()
round16.ETRAIN.update({"m19": 400, "m19_alt": 400})


def _chunk(X):
    from src.models import round9_match
    lib = round9_match.Library()
    return [exact_v4.features(W, lib) for W in X]


N_JOBS = int(os.environ.get("R21_JOBS", "8"))
BLOCK = 400


def _x4_block(X, n_jobs):
    n_jobs = min(n_jobs, len(X))
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(X[i::n_jobs]) for i in range(n_jobs))
    F = np.empty((len(X), len(exact_v4.FEATURE_NAMES)))
    for i in range(n_jobs):
        F[i::n_jobs] = parts[i]
    return F


def x4_features(X, n_jobs=None, tag=None):
    """Blocks of BLOCK windows; with `tag`, each block is checkpointed so a crash resumes."""
    n_jobs = n_jobs or N_JOBS
    out = []
    for s in range(0, len(X), BLOCK):
        part = C.INTERIM / f"x4_part_{tag}_{s}.npy" if tag else None
        if part is not None and part.exists():
            out.append(np.load(part)); continue
        F = _x4_block(X[s:s + BLOCK], n_jobs)
        if part is not None:
            np.save(part, F)
        out.append(F)
        print(f"  x4 {tag} {min(s + BLOCK, len(X))}/{len(X)}", flush=True)
    return np.concatenate(out)


def subset(variant):
    n = len(dataset.load(variant, SETS[variant])["y"])
    return np.sort(np.random.default_rng(C.SEED + 2100 + sum(map(ord, variant))).choice(n, N_SUB, replace=False))


def x4_cache(variant):
    path = C.INTERIM / f"x4_feat_{variant}_{SETS[variant]}_sub{N_SUB}.npy"
    if not path.exists():
        idx = subset(variant)
        X = dataset.load(variant, SETS[variant])["X"][idx].astype(float)
        np.save(path, x4_features(X, tag=f"{variant}_{N_SUB}"))
    return np.load(path)


N_EXTRA = int(os.environ.get("R21_NEXTRA", "0"))
assert N_EXTRA % BLOCK == 0, "R21_NEXTRA must be a multiple of BLOCK so checkpoints line up"


def extra(variant):
    """Windows beyond the subset, in a fixed order (a seeded permutation of the complement);
    the first N_EXTRA are used, so raising N_EXTRA later reuses the computed blocks."""
    n = len(dataset.load(variant, SETS[variant])["y"])
    rest = np.setdiff1d(np.arange(n), subset(variant))
    return np.random.default_rng(C.SEED + 2200 + sum(map(ord, variant))).permutation(rest)[:N_EXTRA]


def x4_extra(variant):
    idx = extra(variant)
    if not len(idx):
        return np.empty((0, len(exact_v4.FEATURE_NAMES)))
    X = dataset.load(variant, SETS[variant])["X"][idx].astype(float)
    return x4_features(X, tag=f"{variant}_extra")


def x4_index(variant):
    """(row indices, x4 rows) for every window with x4: subset + extra."""
    return np.r_[subset(variant), extra(variant)], np.r_[x4_cache(variant), x4_extra(variant)]


def data_extra():
    for v in SETS:
        x4_extra(v); print("x4 extra ready", v, N_EXTRA, flush=True)


def x4_test():
    from src.data import io
    path = C.INTERIM / "x4_feat_test.npy"
    if not path.exists():
        np.save(path, x4_features(io.table_to_cube(io.load_test()), tag="test"))
    return np.load(path)


def data():
    for v in SETS:
        x4_cache(v); print("x4 ready", v, flush=True)
    x4_test(); print("x4 test ready", flush=True)


def _take(obj, idx, n):
    if isinstance(obj, np.ndarray) and obj.ndim >= 1 and len(obj) == n:
        return obj[idx]
    if isinstance(obj, tuple):
        return tuple(_take(o, idx, n) for o in obj)
    if isinstance(obj, dict):
        return {k: _take(v, idx, n) for k, v in obj.items()}
    return obj


_INSTALLED = None


def install(full=False):
    """After round16.install. full=False: load returns the N_SUB subset with x4 attached.
    full=True: load returns every window, x4 attached on the subset and NaN elsewhere.
    fs '...+x4' appends x4. Idempotent per process (a second call with another mode raises)."""
    global _INSTALLED
    if _INSTALLED is not None:
        assert _INSTALLED == full, "install() already called with another mode; use a fresh process"
        return
    _INSTALLED = full
    round16.install(SETS)
    base_load, base_assemble = round12.load, round12.assemble

    def load(variant, per=None):
        keep, F, names, MF, D, dn = base_load(variant, per)
        idx, n = subset(variant), len(keep["y"])
        if full:
            X4 = np.full((n, len(exact_v4.FEATURE_NAMES)), np.nan)
            ix, val = x4_index(variant)
            X4[ix] = val
            return keep, F, names, MF, (D, X4), dn
        keep, F, MF, D = (_take(o, idx, n) for o in (keep, F, MF, D))
        return keep, F, names, MF, (D, x4_cache(variant)), dn

    def assemble(F, names, MF, D, dn, fs):
        D0, X4 = D
        X, nm = base_assemble(F, names, MF, D0, dn, fs.replace("+x4", ""))
        if fs.endswith("+x4"):
            X, nm = np.c_[X, X4], nm + exact_v4.FEATURE_NAMES
        return X, nm
    round12.load, round12.assemble = load, assemble


def ab():
    install()
    piv = round12.cross_validate(("r11+v3+ev", "r11+v3+ev+x4"), SETS, list(SETS), f"{TAG}_ab")
    out = piv.round(4).to_dict("index")
    print(TAG, out, flush=True)
    (C.REPORTS / "tables" / f"{TAG}_ab.json").write_text(json.dumps(out, indent=1))


def full_ab():
    """Train on all windows (x4 NaN off the subset) and compare with round 19's saved OOF
    (same data, folds and features minus x4) on the same validated rows."""
    install(full=True)
    fs = "r11+v3+ev+x4"
    tag = f"{TAG}_full" + (f"_x{N_EXTRA}" if N_EXTRA else "")
    round12.cross_validate((fs,), SETS, list(SETS), tag)
    res = {}
    for v in SETS:
        y = round12.load(v, SETS[v])[0]["y"]
        p19 = np.load(round12.OUT / f"oof_round19_d3_ab_r11pv3pev_{v}.npy")
        p21 = np.load(round12.OUT / f"oof_{tag}_{fs.replace('+', 'p')}_{v}.npy")
        ok = np.isfinite(p19) & np.isfinite(p21)
        sub = np.zeros(len(y), bool); sub[x4_index(v)[0]] = True
        r = lambda p, m: round(float(np.sqrt(np.mean((p[m] - y[m]) ** 2))), 4)
        res[v] = {"n_x4_train_rows": int(sub.sum()), "all_validated": {"n": int(ok.sum()), "round19": r(p19, ok), "round21_full": r(p21, ok)},
                  "x4_rows": {"n": int((ok & sub).sum()), "round19": r(p19, ok & sub), "round21_full": r(p21, ok & sub)}}
    print(TAG, "full", res, flush=True)
    (C.REPORTS / "tables" / f"{tag}_vs_r19.json").write_text(json.dumps(res, indent=1))


def final(fs="r11+v3+ev+x4", full=None):
    """Train (subset, or every window with R21_FULL=1) and predict test -> submission_round21.csv."""
    full = os.environ.get("R21_FULL", "0") == "1" if full is None else full
    import lightgbm as lgb
    import pandas as pd
    from src.data import io
    from src.features import acoustic, decompose
    from src.inference import submission
    from src.models import round11, round14, zoo
    install(full)
    name = TAG + (f"_x{N_EXTRA}" if N_EXTRA else "")
    dat = {v: round12.load(v, SETS[v]) for v in SETS}
    mats = {v: round12.assemble(*dat[v][1:], fs) for v in SETS}
    names = mats["m19"][1]
    X = np.concatenate([mats[v][0] for v in SETS])
    y = np.concatenate([dat[v][0]["y"] for v in SETS])
    pres = np.concatenate([dat[v][0]["present"] for v in SETS])
    reg = zoo.LGBMRegressor("cross_entropy").fit(X, y, None, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(X, pres.astype(float)), 800)
    T = round16._etrain_all()
    em = round16.fit_event_model(T, np.ones(len(T["y"]), bool))
    out_dir = C.ARTIFACTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    em.save_model(str(out_dir / "event_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"fs": fs, "feature_names": names, "train": list(SETS),
                                                      "n_sub": N_SUB, "n_extra": N_EXTRA, "full": full, "etrain": list(round16.ETRAIN)}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); MFt = round11.test_match_features()
    Dt, dn = decompose.compute(Xt, MFt, round11.MATCH_NAMES)
    et = round16.test_cache()
    EVt = round16.aggregate(et, em.predict(et["F"]))
    Ft, tn = round12.assemble(Fa, an, MFt, (((Dt, round14.v3_test()), EVt), x4_test()), dn, fs)
    assert tn == names
    share, score = np.clip(reg.b.predict(Ft), 0, 1), np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / f"submission_{name}.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    prev = pd.read_csv(C.SUBMISSIONS / "submission_round19.csv").set_index("ID").loc[t[C.ID_COL], C.TARGET].to_numpy()
    print("written", out, checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr round19", round(float(np.corrcoef(share, prev)[0, 1]), 3),
          "mean abs change", round(float(np.abs(share - prev).mean()), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "data_extra", "ab", "full_ab", "final"])
    for s in ap.parse_args().steps:
        {"data": data, "data_extra": data_extra, "ab": ab, "full_ab": full_ab, "final": final}[s]()
