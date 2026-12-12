"""Append-only experiment registry (reports/experiments.csv)."""
from __future__ import annotations

import json
import time

import pandas as pd

from src import config as C

REGISTRY = C.REPORTS / "experiments.csv"
COLUMNS = ["exp_id", "timestamp", "hypothesis", "data", "features", "split", "model", "params",
           "seed", "rmse", "score", "mae", "bias", "auc", "rmse_ci95", "fold_rmse",
           "train_s", "peak_mem_mb", "notes", "decision"]


def log(**row):
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    row.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    for k in ("params", "fold_rmse", "rmse_ci95"):
        if k in row and not isinstance(row[k], str):
            row[k] = json.dumps(row[k])
    df = pd.DataFrame([{c: row.get(c, "") for c in COLUMNS}])
    if REGISTRY.exists():
        old = pd.read_csv(REGISTRY)
        old = old[old["exp_id"] != row["exp_id"]]  # re-running an id replaces it
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(REGISTRY, index=False)
