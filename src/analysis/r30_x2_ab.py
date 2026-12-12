"""Round 30 A/B (fold 0, all round-27 windows): round-27 features vs + excess2 (passage dynamics).
Direct LightGBM (round-27 'big' params) and the 50/50 product blend, both with and without x2."""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.features import excess2
from src.models import round27, zoo

THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
k = 0


def x2(v):
    p = C.INTERIM / f"x2_{v}_{round27.PER}.npy"
    if p.exists():
        return np.load(p)
    from src.synth import dataset
    X = dataset.load(v, round27.PER)["X"]
    r = Parallel(n_jobs=THREADS)(delayed(excess2.compute)(X[i:i + 5000]) for i in range(0, len(X), 5000))
    a = np.concatenate([q[0] for q in r]).astype(np.float32); np.save(p, a); return a


L = {v: round27.load(v) for v in round27.VARS}
X2 = {v: x2(v) for v in round27.VARS}
print("x2 ready", flush=True)
td = {kk: np.concatenate([L[v][0][kk] for v in round27.VARS]) for kk in L["c25_a"][0]}
tr = (td["bg_fold"] != k) & (td["clip_fold"] != k)
rep = {}
for tag, use in [("base", False), ("x2", True)]:
    F = np.concatenate([np.column_stack([L[v][1], X2[v]]) if use else L[v][1] for v in round27.VARS])
    names = L["c25_a"][2] + (excess2.NAMES if use else [])
    zoo.LGB_BASE["num_threads"] = THREADS
    m = round27.fit_all(F[tr], {kk: vv[tr] for kk, vv in td.items()}, names)
    for v in round27.VARS:
        va = (L[v][0]["bg_fold"] == k) & (L[v][0]["clip_fold"] == k)
        Fv = np.column_stack([L[v][1], X2[v]])[va] if use else L[v][1][va]
        cf = round27.configs(round27.predict_all(m, Fv))
        for c in ["big|w0.0", "big|w0.5"]:
            rep[f"{tag}|{c}|{v}"] = round(float(np.sqrt(np.mean((cf[c] - L[v][0]["y"][va]) ** 2))), 4)
    print(tag, {kk: vv for kk, vv in rep.items() if kk.startswith(tag)}, flush=True)
(C.REPORTS / "tables" / "round30_x2_ab.json").write_text(json.dumps(rep, indent=1))
