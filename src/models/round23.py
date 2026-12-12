"""Round 23: a second exact-recovery feature set (x6) with the rank-1 background and a deg-3 channel.

Round 22e diagnostics (r22_x4_diag + r22_label_rules, 480 windows per set): X4_BG=rank1 X4_DEG=3
cuts raw soft-rule RMSE on m19_alt 0.091 -> 0.080 (softall0.02 0.089 -> 0.084) and is about neutral
on m19 (0.076 -> 0.078). X4_D_ALL helped m19 but hurt m19_alt and is 5-8x slower, so it is not used.

x6 = the 11 x4 features + the 7 x5 rule features from one rank-1 / deg-3 search, on the same rows as
round 22 (round 21 subset + R21_NEXTRA extra per set, plus test). The model gets x4 + x5 + x6.

  V3_CHAN_DEG=3 R21_FULL=1 R21_NEXTRA=12000 R21_JOBS=12 python -m src.models.round23 data full_ab final
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4, round12, round21, round22
from src.synth import dataset

SETS = round21.SETS
TAG = "round23"
BLOCK = round21.BLOCK
X6_NAMES = [n.replace("x4_", "x6_") for n in exact_v4.FEATURE_NAMES] + \
           [n.replace("x5_", "x6_") for n in exact_v4.X5_NAMES]
NX6 = len(X6_NAMES)


def features6(W, lib):
    tr = {}
    r = exact_v4.analyse(W, lib, tr)
    f4 = [r["share"], np.log1p(r["cost"]), np.log1p(r["cost0"]), np.log1p(r["cost0"]) - np.log1p(r["cost"]),
          r["share_allv"], np.log1p(r["cost_allv"]), r["n_ev"], r["n_v"], r["share_top"],
          np.sign(r["margin_top"]) * np.log1p(abs(r["margin_top"])), np.log1p(r["cost_base"])]
    res = [(float(x[0]), float(x[1]), "".join(x[2])) for x in tr["res"]]
    return f4 + exact_v4.label_features(res), res


def _chunk(X):
    from src.models import round9_match
    old = exact_v4.BG, exact_v4.DEG
    exact_v4.BG, exact_v4.DEG = "rank1", 3
    try:
        lib = round9_match.Library()
        return [features6(W, lib) for W in X]
    finally:
        exact_v4.BG, exact_v4.DEG = old


def x6_features(X, tag):
    out = []
    for s in range(0, len(X), BLOCK):
        part = C.INTERIM / f"x6_part_{tag}_{s}.npy"
        if part.exists():
            out.append(np.load(part)); continue
        Xb = X[s:s + BLOCK]
        nj = min(round21.N_JOBS, len(Xb))
        parts = Parallel(n_jobs=nj)(delayed(_chunk)(Xb[i::nj]) for i in range(nj))
        F = np.empty((len(Xb), NX6)); R = [None] * len(Xb)
        for i in range(nj):
            for j, (f, r) in zip(range(i, len(Xb), nj), parts[i]):
                F[j], R[j] = f, r
        with open(C.INTERIM / f"x6_res_{tag}_{s}.pkl", "wb") as fh:
            pickle.dump(R, fh)
        np.save(part, F)
        out.append(F)
        print(f"  x6 {tag} {min(s + BLOCK, len(X))}/{len(X)}", flush=True)
    return np.concatenate(out)


def x6_train(variant):
    """x6 rows aligned with round21.x4_index(variant)[0] (subset then extra)."""
    X = dataset.load(variant, SETS[variant])["X"]
    a = x6_features(X[round21.subset(variant)].astype(float), f"{variant}_sub")
    idx = round21.extra(variant)
    b = x6_features(X[idx].astype(float), f"{variant}_extra") if len(idx) else np.empty((0, NX6))
    return np.r_[a, b]


def x6_test():
    from src.data import io
    return x6_features(io.table_to_cube(io.load_test()), "test")


def data():
    x6_test(); print("x6 test ready", flush=True)
    for v in SETS:
        x6_train(v); print("x6 ready", v, flush=True)


_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    round22.install()
    load0, assemble0 = round12.load, round12.assemble

    def load(variant, per=None):
        keep, F, names, MF, D, dn = load0(variant, per)
        X6 = np.full((len(keep["y"]), NX6), np.nan)
        X6[round21.x4_index(variant)[0]] = x6_train(variant)
        return keep, F, names, MF, (D, X6), dn

    def assemble(F, names, MF, D, dn, fs):
        D0, X6 = D
        if X6.shape[1] == len(exact_v4.FEATURE_NAMES):      # test path: D = (((Dt, v3), EV), x4)
            D0, X6 = (D, round22.x5_test()), x6_test()
        X, nm = assemble0(F, names, MF, D0, dn, fs.replace("+x6", ""))
        if fs.endswith("+x6"):
            X, nm = np.c_[X, X6], nm + X6_NAMES
        return X, nm
    round12.load, round12.assemble = load, assemble


FS = "r11+v3+ev+x4+x5+x6"


def full_ab():
    """Train on all windows (x4/x5/x6 NaN off the x4 rows); compare with round 22's OOF."""
    install()
    tag = f"{TAG}_full_x{round21.N_EXTRA}"
    round12.cross_validate((FS,), SETS, list(SETS), tag)
    res = {}
    for v in SETS:
        y = round12.load(v, SETS[v])[0]["y"]
        p22 = np.load(round12.OUT / f"oof_round22_full_x12000_r11pv3pevpx4px5_{v}.npy")
        p23 = np.load(round12.OUT / f"oof_{tag}_{FS.replace('+', 'p')}_{v}.npy")
        ok = np.isfinite(p22) & np.isfinite(p23)
        sub = np.zeros(len(y), bool); sub[round21.x4_index(v)[0]] = True
        r = lambda p, m: round(float(np.sqrt(np.mean((p[m] - y[m]) ** 2))), 4)
        res[v] = {"all_validated": {"n": int(ok.sum()), "round22": r(p22, ok), "round23": r(p23, ok)},
                  "x4_rows": {"n": int((ok & sub).sum()), "round22": r(p22, ok & sub), "round23": r(p23, ok & sub)}}
    print(TAG, res, flush=True)
    (C.REPORTS / "tables" / f"{tag}_vs_r22.json").write_text(json.dumps(res, indent=1))


def final():
    """Round 21's final path with x5 and x6 appended -> submissions/submission_round23_x12000.csv."""
    import pandas as pd
    install()
    round21.TAG = TAG
    round21.final(fs=FS, full=True)
    sub = C.SUBMISSIONS / f"submission_{TAG}_x{round21.N_EXTRA}.csv"
    prev = pd.read_csv(C.SUBMISSIONS / "submission_round22_x12000.csv").set_index("ID")
    cur = pd.read_csv(sub).set_index("ID")
    print("corr round22_x12000", round(float(np.corrcoef(cur.loc[prev.index, C.TARGET], prev[C.TARGET])[0, 1]), 3),
          "mean abs change", round(float((cur.loc[prev.index, C.TARGET] - prev[C.TARGET]).abs().mean()), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "full_ab", "final"])
    for s in ap.parse_args().steps:
        {"data": data, "full_ab": full_ab, "final": final}[s]()
