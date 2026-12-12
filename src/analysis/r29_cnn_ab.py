"""Round 29 quick A/B (fold 0, subsample): plain CNN (cnn.py) vs multi-task CNN (cnn2.py).
Train: N_TR windows from the fold-0 training blocks of c25_a + c25_b; validate on the fold-0 diagonal
blocks of each variant. Same epochs, seed and threads for both."""
import json
import sys

import numpy as np
import torch

from src import config as C
from src.models import cnn, cnn2, round27
from src.synth import dataset

N_TR = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
EP = int(sys.argv[2]) if len(sys.argv) > 2 else 6
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
k = 0
rng = np.random.default_rng(0)
D = {}
for v in round27.VARS:
    d = dataset.load(v, round27.PER); P = np.load(C.INTERIM / f"parts_{v}_{round27.PER}.npy")
    D[v] = (d["X"], d["y"], d["present"], P, d["bg_fold"], d["clip_fold"])
Xtr, ytr, ptr, Ptr = [], [], [], []
for v, (X, y, p, P, bf, cf) in D.items():
    tr = np.flatnonzero((bf != k) & (cf != k)); s = rng.choice(tr, N_TR // 2, replace=False)
    Xtr.append(X[s]); ytr.append(y[s]); ptr.append(p[s]); Ptr.append(P[s])
Xtr, ytr, ptr, Ptr = (np.concatenate(a) for a in (Xtr, ytr, ptr, Ptr))
rep = {"n_train": N_TR, "epochs": EP}
models = {"cnn": lambda: cnn.CNNModel(epochs=EP).fit(Xtr.astype(float), ytr, ptr),
          "cnn2": lambda: cnn2.CNN2(epochs=EP).fit(Xtr.astype(float), ytr, ptr, Ptr)}
for name, mk in models.items():
    m = mk()
    for v, (X, y, p, P, bf, cf) in D.items():
        va = (bf == k) & (cf == k)
        e = m.predict(X[va].astype(float)) - y[va]
        rep[f"{name}|{v}"] = round(float(np.sqrt(np.mean(e ** 2))), 4)
    print(name, {kk: vv for kk, vv in rep.items() if kk.startswith(name)}, flush=True)
print(json.dumps(rep, indent=1))
(C.REPORTS / "tables" / f"round29_cnn_ab_{N_TR}.json").write_text(json.dumps(rep, indent=1))
