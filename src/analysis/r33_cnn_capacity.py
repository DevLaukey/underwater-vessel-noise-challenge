"""Round 33 A/B (fold 0, all round-27 windows): does CNN capacity keep paying after width 32 (round 32, LB 0.846)?

Variants vs the round-31 width-32 / 10-epoch baseline (artifacts/round28/r31_w32e10s0_fold0.npz): width 48 and 64 at
10 epochs, width 32 at 16 epochs, plus a 2-model ensemble of width 32 with the best new variant. Each is blended with
round 28's fold-0 LightGBM at a in {0.5, 0.6, 0.7} and judged by the worst of c25_a / c25_b (fixed rule, no LB use).
"""
import json
import sys

import numpy as np
import torch

from src import config as C
from src.models import cnn, round27, round28
from src.synth import dataset

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
VARS = round27.VARS
k = 0
z = np.load(round28.OUT / "fold_0.npz")
D = {v: dataset.load(v, round27.PER) for v in VARS}
cat = lambda key: np.concatenate([D[v][key] for v in VARS])  # noqa: E731
tX, ty, tp, bf, cf = cat("X"), cat("y"), cat("present"), cat("bg_fold"), cat("clip_fold")
tr = (bf != k) & (cf != k)
b = np.load(round28.OUT / "r31_w32e10s0_fold0.npz")
preds = {"w32e10": {v: b[v] for v in VARS}}
for name, kw in [("w48e10", dict(width=48, epochs=10)), ("w64e10", dict(width=64, epochs=10)),
                 ("w32e16", dict(width=32, epochs=16))]:
    ck = round28.OUT / f"r33_{name}_fold0.npz"
    if ck.exists():
        zz = np.load(ck); preds[name] = {v: zz[v] for v in VARS}; continue
    m = cnn.CNNModel(**kw).fit(tX[tr].astype(float), ty[tr], tp[tr])
    preds[name] = {v: m.predict(D[v]["X"][z[f"{v}_idx"]].astype(float)) for v in VARS}
    np.savez(ck, **preds[name])
    print(name, "trained", flush=True)


def score(p):
    out = {}
    for a in (0.5, 0.6, 0.7):
        r = {v: float(np.sqrt(np.mean(((1 - a) * z[f"{v}_lgb"] + a * p[v] - D[v]["y"][z[f"{v}_idx"]]) ** 2)))
             for v in VARS}
        out[a] = (max(r.values()), r)
    a = min(out, key=lambda x: out[x][0])
    return {"a": a, "worst": round(out[a][0], 4), **{v: round(out[a][1][v], 4) for v in VARS}}


rep = {n: score(p) for n, p in preds.items()}
best_new = min((n for n in rep if n != "w32e10"), key=lambda n: rep[n]["worst"])
rep[f"ens_w32+{best_new}"] = score({v: (preds["w32e10"][v] + preds[best_new][v]) / 2 for v in VARS})
print(json.dumps(rep, indent=1), flush=True)
(C.REPORTS / "tables" / "round33_cnn_capacity.json").write_text(json.dumps(rep, indent=1))
