"""Loading and schema validation for the challenge files.

Band values are levels in the source-export dB convention (10*log10 of band
mean-square, per the starter notebook). Missing cells are unavailable
measurements, never silence: they stay NaN everywhere in this project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C


def db_to_energy(level_db):
    """Relative linear energy 10^(L/10). Absolute calibration is not implied."""
    return np.power(10.0, np.asarray(level_db, dtype=np.float64) / 10.0)


def energy_to_db(energy):
    return 10.0 * np.log10(np.asarray(energy, dtype=np.float64))


def load_test(path=C.TEST_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={C.ID_COL: str})
    validate_test_schema(df)
    return df


def validate_test_schema(df: pd.DataFrame) -> None:
    expected = [C.ID_COL] + C.TEST_FEATURE_COLUMNS
    if df.columns.tolist() != expected:
        missing = set(expected) - set(df.columns)
        extra = set(df.columns) - set(expected)
        raise ValueError(f"Test schema mismatch; missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    if not df[C.ID_COL].is_unique or df[C.ID_COL].isna().any():
        raise ValueError("Test IDs must be unique and non-null")
    vals = df[C.TEST_FEATURE_COLUMNS].to_numpy(np.float64)
    if np.isinf(vals).any():
        raise ValueError("Infinite band levels in test")


def load_sample_submission(path=C.SAMPLE_SUBMISSION_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={C.ID_COL: str})
    if df.columns.tolist() != C.SUBMISSION_COLUMNS:
        raise ValueError(f"Unexpected sample submission columns {df.columns.tolist()}")
    return df


def table_to_cube(df: pd.DataFrame) -> np.ndarray:
    """Test-format table -> float64 array (n_windows, 15 minutes, 25 bands) in dB."""
    return df[C.TEST_FEATURE_COLUMNS].to_numpy(np.float64).reshape(-1, C.N_MINUTES, C.N_BANDS)


def cube_to_table(cube: np.ndarray, ids) -> pd.DataFrame:
    cube = np.asarray(cube, dtype=np.float64)
    if cube.shape[1:] != (C.N_MINUTES, C.N_BANDS):
        raise ValueError(f"Cube shape {cube.shape} is not (n, 15, 25)")
    out = pd.DataFrame(cube.reshape(len(cube), -1), columns=C.TEST_FEATURE_COLUMNS)
    out.insert(0, C.ID_COL, list(ids))
    return out


SA_META_COLUMNS = ["site", "recorder", "station_token", "sample_rate_hz", "file_kind",
                   "src_file", "file_date", "t", "dur",
                   "qc_duration_ge55", "qc_25band_finite", "qc_25band_spread_ge6"]


def sa_station_files():
    return sorted(C.SA_ACOUSTICS_DIR.glob("*.parquet"))


def load_sa_station(path, common_bands_only=True) -> pd.DataFrame:
    cols = SA_META_COLUMNS + (C.TOL_COLUMNS if common_bands_only else [])
    df = pd.read_parquet(path, columns=cols if common_bands_only else None)
    df["site_id"] = df["site"].str.extract(r"^(\d+)")[0].astype(int)
    return df


def load_sa_all(common_bands_only=True) -> pd.DataFrame:
    return pd.concat([load_sa_station(p, common_bands_only) for p in sa_station_files()],
                     ignore_index=True)
