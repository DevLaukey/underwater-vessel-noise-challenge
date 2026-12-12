"""Round 31 A/B (fold 0, all round-27 windows): CNN variants, scored alone and blended 50/50 with round 28's
fold-0 LightGBM predictions (artifacts/round28/fold_0.npz, which also holds the width-16 / 10-epoch CNN)."""
import json
import sys

import numpy as np
import torch

from src import config as C
from src.models import cnn, round27, round28
from src.synth import dataset

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
k = 0
z = np.load(round28.OUT / "fold_0.npz")
D = {v: dataset.load(v, round27.PER) for v in round27.VARS}
tX = np.concatenate([D[v]["X"] for v in round27.VARS])
ty = np.concatenate([D[v]["y"] for v in round27.VARS]); tp = np.concatenate([D[v]["present"] for v in round27.VARS])
bf = np.concatenate([D[v]["bg_fold"] for v in round27.VARS]); cf = np.concatenate([D[v]["clip_fold"] for v in round27.VARS])
tr = (bf != k) & (cf != k)
preds = {"w16e10s0": {v: z[f"{v}_cnn"] for v in round27.VARS}}
for name, kw in [("w16e10s1", dict(width=16, epochs=10, seed=C.SEED + 1)), ("w32e10s0", dict(width=32, epochs=10))]:
    m = cnn.CNNModel(**kw).fit(tX[tr].astype(float), ty[tr], tp[tr])
    preds[name] = {v: m.predict(D[v]["X"][z[f"{v}_idx"]].astype(float)) for v in round27.VARS}
    np.savez(round28.OUT / f"r31_{name}_fold0.npz", **preds[name])
    print(name, "trained", flush=True)
preds["ens2_w16"] = {v: (preds["w16e10s0"][v] + preds["w16e10s1"][v]) / 2 for v in round27.VARS}
preds["ens3"] = {v: (preds["w16e10s0"][v] + preds["w16e10s1"][v] + preds["w32e10s0"][v]) / 3 for v in round27.VARS}
rep = {}
for name, p in preds.items():
    for v in round27.VARS:
        y = D[v]["y"][z[f"{v}_idx"]]
        rep[f"{name}|alone|{v}"] = round(float(np.sqrt(np.mean((p[v] - y) ** 2))), 4)
        rep[f"{name}|blend|{v}"] = round(float(np.sqrt(np.mean((0.5 * z[f"{v}_lgb"] + 0.5 * p[v] - y) ** 2))), 4)
print(json.dumps(rep, indent=1))
(C.REPORTS / "tables" / "round31_cnn_variants.json").write_text(json.dumps(rep, indent=1))
