"""Round 22: x5 labeling-rule features (exact_v4.label_features) on top of round 21 (x4).

Same windows as round 21's x4 (subset + R21_NEXTRA extra per set, plus test), same folds. The x4
search is rerun to recover every labeling's fit; per-labeling fits are saved next to the features
(x5_res_<tag>_<start>.pkl) so later labeling rules need no new search.

  V3_CHAN_DEG=3 R21_NEXTRA=12000 R21_JOBS=12 python -m src.models.round22 data full_ab final
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4, round12, round21
from src.synth import dataset

SETS = round21.SETS
TAG = "round22"
BLOCK = round21.BLOCK
NX5 = len(exact_v4.X5_NAMES)


def _chunk(X):
    from src.models import round9_match
    lib = round9_match.Library()
    return [exact_v4.features5(W, lib) for W in X]


def x5_features(X, tag):
    out = []
    for s in range(0, len(X), BLOCK):
        part = C.INTERIM / f"x5_part_{tag}_{s}.npy"
        if part.exists():
            out.append(np.load(part)); continue
        Xb = X[s:s + BLOCK]
        nj = min(round21.N_JOBS, len(Xb))
        parts = Parallel(n_jobs=nj)(delayed(_chunk)(Xb[i::nj]) for i in range(nj))
        F = np.empty((len(Xb), NX5)); R = [None] * len(Xb)
        for i in range(nj):
            for j, (f, r) in zip(range(i, len(Xb), nj), parts[i]):
                F[j], R[j] = f, r
        with open(C.INTERIM / f"x5_res_{tag}_{s}.pkl", "wb") as fh:
            pickle.dump(R, fh)
        np.save(part, F)
        out.append(F)
        print(f"  x5 {tag} {min(s + BLOCK, len(X))}/{len(X)}", flush=True)
    return np.concatenate(out)


def x5_train(variant):
    """x5 rows aligned with round21.x4_index(variant)[0] (subset then extra)."""
    X = dataset.load(variant, SETS[variant])["X"]
    a = x5_features(X[round21.subset(variant)].astype(float), f"{variant}_sub")
    idx = round21.extra(variant)
    b = x5_features(X[idx].astype(float), f"{variant}_extra") if len(idx) else np.empty((0, NX5))
    return np.r_[a, b]


def x5_test():
    from src.data import io
    return x5_features(io.table_to_cube(io.load_test()), "test")


def data():
    for v in SETS:
        x5_train(v); print("x5 ready", v, flush=True)
    x5_test(); print("x5 test ready", flush=True)


_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    round21.install(full=True)
    load0, assemble0 = round12.load, round12.assemble

    def load(variant, per=None):
        keep, F, names, MF, D, dn = load0(variant, per)
        X5 = np.full((len(keep["y"]), NX5), np.nan)
        X5[round21.x4_index(variant)[0]] = x5_train(variant)
        return keep, F, names, MF, (D, X5), dn

    def assemble(F, names, MF, D, dn, fs):
        D0, X5 = D
        X, nm = assemble0(F, names, MF, D0, dn, fs.replace("+x5", ""))
        if fs.endswith("+x5"):
            X, nm = np.c_[X, X5], nm + exact_v4.X5_NAMES
        return X, nm
    round12.load, round12.assemble = load, assemble


FS = "r11+v3+ev+x4+x5"


def full_ab():
    """Train on all windows (x4/x5 NaN off the x4 rows); compare with round 21 (x12000) OOF."""
    install()
    tag = f"{TAG}_full_x{round21.N_EXTRA}"
    round12.cross_validate((FS,), SETS, list(SETS), tag)
    res = {}
    for v in SETS:
        y = round12.load(v, SETS[v])[0]["y"]
        p21 = np.load(round12.OUT / f"oof_round21_full_x12000_r11pv3pevpx4_{v}.npy")
        p22 = np.load(round12.OUT / f"oof_{tag}_{FS.replace('+', 'p')}_{v}.npy")
        ok = np.isfinite(p21) & np.isfinite(p22)
        sub = np.zeros(len(y), bool); sub[round21.x4_index(v)[0]] = True
        r = lambda p, m: round(float(np.sqrt(np.mean((p[m] - y[m]) ** 2))), 4)
        res[v] = {"all_validated": {"n": int(ok.sum()), "round21": r(p21, ok), "round22": r(p22, ok)},
                  "x4_rows": {"n": int((ok & sub).sum()), "round21": r(p21, ok & sub), "round22": r(p22, ok & sub)}}
    print(TAG, res, flush=True)
    (C.REPORTS / "tables" / f"{tag}_vs_r21.json").write_text(json.dumps(res, indent=1))


def final():
    """Round 21's final with x5 appended -> submissions/submission_round22.csv."""
    import pandas as pd
    install()
    # Reuse round21.final's training/prediction path. Its test assembly passes D = (..., x4_test());
    # training rows already carry x5 from load(), so only the test call is wrapped.
    orig_assemble = round12.assemble

    def assemble(F, names, MF, D, dn, fs):
        if isinstance(D, tuple) and len(D) == 2 and isinstance(D[1], np.ndarray) and D[1].shape[1] == len(exact_v4.FEATURE_NAMES):
            D = (D, x5_test())            # test path: D = (((Dt, v3), EV), x4)
        return orig_assemble(F, names, MF, D, dn, fs)
    round12.assemble = assemble
    round21.TAG = TAG
    round21.final(fs=FS, full=True)
    sub = C.SUBMISSIONS / f"submission_{TAG}_x{round21.N_EXTRA}.csv"
    prev = pd.read_csv(C.SUBMISSIONS / "submission_round21_x12000.csv").set_index("ID")
    cur = pd.read_csv(sub).set_index("ID")
    print("corr round21_x12000", round(float(np.corrcoef(cur.loc[prev.index, C.TARGET], prev[C.TARGET])[0, 1]), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "full_ab", "final"])
    for s in ap.parse_args().steps:
        {"data": data, "full_ab": full_ab, "final": final}[s]()
