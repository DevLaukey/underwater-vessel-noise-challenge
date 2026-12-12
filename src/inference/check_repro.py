"""Compare two submission files within an explicit tolerance.

Tolerance: max |difference| <= 1e-6 for both columns (CPU float32 CNN
inference may differ in the last bits across thread counts; LightGBM with
deterministic=True is bit-stable).

Run: python -m src.inference.check_repro A.csv B.csv
"""
import json
import sys

import numpy as np
import pandas as pd

from src import config as C

TOL = 1e-6


def compare(a, b):
    A = pd.read_csv(a, dtype={C.ID_COL: str}); B = pd.read_csv(b, dtype={C.ID_COL: str})
    out = {"same_columns": A.columns.tolist() == B.columns.tolist(),
           "same_ids_and_order": A[C.ID_COL].tolist() == B[C.ID_COL].tolist()}
    for c in (C.TARGET, C.SCORE):
        out[f"max_abs_diff_{c}"] = float(np.max(np.abs(A[c].to_numpy() - B[c].to_numpy())))
    out["tolerance"] = TOL
    out["reproduced"] = out["same_columns"] and out["same_ids_and_order"] and all(
        out[f"max_abs_diff_{c}"] <= TOL for c in (C.TARGET, C.SCORE))
    return out


if __name__ == "__main__":
    r = compare(sys.argv[1], sys.argv[2])
    print(json.dumps(r, indent=2))
    sys.exit(0 if r["reproduced"] else 1)
