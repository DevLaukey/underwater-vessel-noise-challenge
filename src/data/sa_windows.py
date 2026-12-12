"""Build a bank of real 15-minute South African background windows.

Each window is 15 consecutive clock-minute slots from a single recorder. A slot
is NaN (whole minute missing, as in Test.csv) when there is no record or the
record fails screening:
  * dur < 55 s (incomplete minute),
  * any of the 25 common bands non-finite or <= 20 dB (sentinel / invalid values),
  * band spread < 1 dB (constant export rows),
  * band vector identical to the previous minute (stuck export),
  * first complete minute after a recording gap (> 90 s) or a partial record:
    recorder start-up transient, +8 to +25 dB at 1-4 kHz at Cape Recife,
    Riy Banks and Richards Bay (reports/test_shift_diagnostics.md, section 7).
Windows with more than MAX_MISSING missing minutes are discarded.

These windows are unlabelled real measurements. They are used as *backgrounds*
for controlled additions, never as confirmed vessel-free negatives: natural
vessel noise may be present in them, exactly as in the organisers' design.

Run: python -m src.data.sa_windows
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.data import io

MIN_DUR_S = 55.0
MIN_LEVEL_DB = 20.0
MIN_SPREAD_DB = 1.0
MAX_MISSING = 3
RUN_GAP_S = 90.0
CAP_PER_RECORDER = 4000
BANK_PATH = C.INTERIM / "sa_background_windows.npz"


def screen_minutes(df: pd.DataFrame) -> np.ndarray:
    """Boolean validity per row (row order of df, assumed sorted by time)."""
    L = df[C.TOL_COLUMNS].to_numpy(np.float64)
    ok = (df["dur"].to_numpy() >= MIN_DUR_S)
    ok &= np.isfinite(L).all(1) & (L > MIN_LEVEL_DB).all(1)
    ok &= (L.max(1) - L.min(1)) >= MIN_SPREAD_DB
    same_as_prev = np.zeros(len(df), bool)
    same_as_prev[1:] = (L[1:] == L[:-1]).all(1)
    ok &= ~same_as_prev
    # Start-up transient: first full-length record after a gap or a partial record.
    dur = df["dur"].to_numpy()
    gap = np.ones(len(df), bool)
    gap[1:] = (np.diff(df["t"].to_numpy()).astype("timedelta64[ms]").astype(np.float64) / 1e3 > RUN_GAP_S)
    gap[1:] |= dur[:-1] < MIN_DUR_S
    # Propagate across consecutive partial records so the first complete one is dropped.
    start = np.zeros(len(df), bool)
    pending = False
    for i in range(len(df)):
        pending = pending or gap[i]
        if pending and dur[i] >= MIN_DUR_S:
            start[i] = True
            pending = False
    ok &= ~start
    return ok


def recorder_windows(g: pd.DataFrame, rng: np.random.Generator):
    g = g.sort_values("t")
    ok = screen_minutes(g)
    minute = g["t"].dt.floor("min").to_numpy("datetime64[m]").astype(np.int64)
    L = g[C.TOL_COLUMNS].to_numpy(np.float32)
    # Keep first record per clock minute.
    _, first = np.unique(minute, return_index=True)
    minute, L, ok = minute[first], L[first], ok[first]
    # Grid offset: the one giving most usable windows (matters for duty-cycled
    # recorders, e.g. Cape Recife / Riy Banks record 13 min per hour).
    best = None
    for offset in range(C.N_MINUTES):
        slot = minute[ok] - (minute.min() + offset)
        slot = slot[slot >= 0]
        n_valid = np.bincount(slot // C.N_MINUTES)
        n_good = int((n_valid >= C.N_MINUTES - MAX_MISSING).sum())
        if best is None or n_good > best[1]:
            best = (offset, n_good)
    start0 = minute.min() + best[0]
    slot = minute - start0
    keep = slot >= 0
    slot, L, ok = slot[keep], L[keep], ok[keep]
    win = slot // C.N_MINUTES
    pos = slot % C.N_MINUTES
    n_win = int(win.max()) + 1 if len(win) else 0
    cube = np.full((n_win, C.N_MINUTES, C.N_BANDS), np.nan, np.float32)
    cube[win[ok], pos[ok]] = L[ok]
    n_missing = np.isnan(cube).all(2).sum(1)
    good = np.flatnonzero(n_missing <= MAX_MISSING)
    if len(good) > CAP_PER_RECORDER:
        good = np.sort(rng.choice(good, CAP_PER_RECORDER, replace=False))
    starts = (start0 + good * C.N_MINUTES).astype("datetime64[m]")
    return cube[good], starts


def build_bank(seed=C.SEED):
    rng = np.random.default_rng(seed)
    cubes, meta = [], []
    for path in io.sa_station_files():
        df = io.load_sa_station(path)
        for rec, g in df.groupby("recorder", sort=True):
            cube, starts = recorder_windows(g, rng)
            cubes.append(cube)
            meta.append(pd.DataFrame({
                "site": g["site"].iloc[0], "site_id": int(g["site_id"].iloc[0]),
                "recorder": rec, "start": starts,
            }))
    cube = np.concatenate(cubes)
    meta = pd.concat(meta, ignore_index=True)
    meta["recorder_site"] = meta["site_id"].astype(str) + "|" + meta["recorder"]
    return cube, meta


def save_bank(cube, meta, path=BANK_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cube=cube)
    meta.to_parquet(path.with_suffix(".meta.parquet"), index=False)


def load_bank(path=BANK_PATH):
    cube = np.load(path)["cube"].astype(np.float64)
    meta = pd.read_parquet(path.with_suffix(".meta.parquet"))
    return cube, meta


if __name__ == "__main__":
    cube, meta = build_bank()
    save_bank(cube, meta)
    miss = np.isnan(cube).all(2)
    print(cube.shape)
    print(meta.groupby("recorder_site").size().to_string())
    print("missing minutes per window:", pd.Series(miss.sum(1)).value_counts().sort_index().to_dict())
    print("missing by position:", np.round(miss.mean(0), 3).tolist())
