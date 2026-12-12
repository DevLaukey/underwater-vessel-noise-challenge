"""Project-wide paths and acoustic constants."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Raw inputs (never modified).
TEST_CSV = ROOT / "Test (1).csv"
SAMPLE_SUBMISSION_CSV = ROOT / "sample_submission.csv"
SA_DIR = ROOT / "South_African_Real_Acoustics"
SA_ACOUSTICS_DIR = SA_DIR / "acoustics"
SA_STATIONS_CSV = SA_DIR / "stations.csv"
SA_RECORDERS_CSV = SA_DIR / "recorders.csv"

# External data (VTUAD, CC BY 4.0, Zenodo record 23037895).
VTUAD_DIR = ROOT / "data" / "external" / "vtuad"
VTUAD_RAW = VTUAD_DIR / "raw"

# Derived outputs.
INTERIM = ROOT / "data" / "interim"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
SUBMISSIONS = ROOT / "submissions"

SEED = 20261017

# Window geometry of the scored test.
N_MINUTES = 15
N_BANDS = 25
# Base-10 decidecade centres 10^(1.5 + 0.1 k), k = 0..24 -> 31.6 Hz .. 7943.3 Hz.
BAND_CENTRES_HZ = 10.0 ** (1.5 + 0.1 * np.arange(N_BANDS))
# Column suffixes exactly as spelled in Test.csv and the SA parquet files.
BAND_LABELS = [
    "31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5",
    "251.2", "316.2", "398.1", "501.2", "631", "794.3", "1000", "1258.9",
    "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9", "6309.6", "7943.3",
]
TOL_COLUMNS = [f"TOL_{b}" for b in BAND_LABELS]
TEST_FEATURE_COLUMNS = [f"m{m:02d}_TOL_{b}" for m in range(1, N_MINUTES + 1) for b in BAND_LABELS]

ID_COL = "ID"
TARGET = "share_added_vessel"
SCORE = "score_added_vessel"
SUBMISSION_COLUMNS = [ID_COL, TARGET, SCORE]
