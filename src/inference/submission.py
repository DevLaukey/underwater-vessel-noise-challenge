"""Submission construction and independent validation against the template."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src.data import io


def build(ids, share, score) -> pd.DataFrame:
    sample = io.load_sample_submission()
    pred = pd.DataFrame({C.ID_COL: list(ids), C.TARGET: np.asarray(share, float),
                         C.SCORE: np.asarray(score, float)})
    if not pred[C.ID_COL].is_unique:
        raise ValueError("Duplicate IDs in predictions")
    out = sample[[C.ID_COL]].merge(pred, on=C.ID_COL, how="left", validate="one_to_one")
    return out[C.SUBMISSION_COLUMNS]


def validate_file(path) -> dict:
    """Re-open a written CSV and check it against sample_submission.csv."""
    sample = io.load_sample_submission()
    sub = pd.read_csv(path, dtype={C.ID_COL: str})
    vals = sub[[C.TARGET, C.SCORE]].to_numpy(float) if set([C.TARGET, C.SCORE]) <= set(sub.columns) else np.empty((0, 2))
    checks = {
        "columns_exact": sub.columns.tolist() == C.SUBMISSION_COLUMNS,
        "row_count": int(len(sub)), "expected_rows": int(len(sample)),
        "row_count_ok": len(sub) == len(sample),
        "ids_unique": bool(sub[C.ID_COL].is_unique),
        "ids_set_equal": set(sub[C.ID_COL]) == set(sample[C.ID_COL]),
        "row_order_matches_template": sub[C.ID_COL].tolist() == sample[C.ID_COL].tolist(),
        "no_missing": bool(sub.notna().all().all()),
        "finite": bool(np.isfinite(vals).all()) if vals.size else False,
        "in_unit_interval": bool(((vals >= 0) & (vals <= 1)).all()) if vals.size else False,
        "no_extra_index_column": not any(c.lower().startswith("unnamed") for c in sub.columns),
    }
    if vals.size:
        for j, c in enumerate([C.TARGET, C.SCORE]):
            checks[f"{c}_min"] = float(vals[:, j].min()); checks[f"{c}_max"] = float(vals[:, j].max())
            checks[f"{c}_mean"] = float(vals[:, j].mean())
    checks["all_passed"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return checks


def write(df: pd.DataFrame, path, report_path=None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.8f")
    checks = validate_file(path)
    if report_path is not None:
        report_path.write_text(json.dumps(checks, indent=2))
    if not checks["all_passed"]:
        raise ValueError(f"Submission validation failed: {checks}")
    return checks
