"""Station-held-out fold models for the research write-up (reports/writeup_declaration.md).

Run on the GPU: .venv-gpu/Scripts/python -u -m src.writeup.train_folds
"""
from __future__ import annotations

import time

import numpy as np
import torch

from src import config as C
from src.analysis import r49_traj as r49
from src.evaluation import splits
from src.models import cnn, round35, round37

OUT = C.ARTIFACTS / "writeup"
NAME = "w96e10x"


def to_half(src, dst):
    ck = torch.load(src, weights_only=False, map_location="cpu")
    ck["state"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["state"].items()}
    torch.save(ck, dst)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full = {0: r49.OUT / f"{NAME}_fold0_J.pt", **{k: OUT / f"{NAME}_fold{k}.pt" for k in range(1, splits.N_FOLDS)}}
    todo = [k for k, p in full.items() if not p.exists()]
    if todo:
        rr = list(r49.load_sets())
        _, tX, ty, tp, bf, cf = round35._data()
        for k in todo:
            t0 = time.time()
            m0 = (bf != k) & (cf != k)
            mm = [(R["bg_fold"] != k) & (R["clip_fold"] != k) for R in rr]
            X = np.concatenate([tX[m0]] + [R["X"][m] for R, m in zip(rr, mm)]).astype(float)
            y = np.concatenate([ty[m0]] + [R["y"][m] for R, m in zip(rr, mm)])
            p = np.concatenate([tp[m0]] + [R["present"][m] for R, m in zip(rr, mm)])
            cnn.CNNModel(**round37.MEMBERS[NAME]).fit(X, y, p).save(full[k])
            print("fold", k, "windows", len(y), round((time.time() - t0) / 60, 1), "min", flush=True)
            del X
            torch.cuda.empty_cache()
    for k, p in full.items():
        to_half(p, OUT / f"{NAME}_fold{k}_f16.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
