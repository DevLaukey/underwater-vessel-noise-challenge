"""Data-quality audit of the South African real-acoustics archive and the test set.

Writes reports/tables/*.csv and figures/eda_*.png. Run: python -m src.analysis.sa_audit
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.data import io

TABLES = C.REPORTS / "tables"


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    sa = io.load_sa_all(common_bands_only=True)
    L = sa[C.TOL_COLUMNS].to_numpy(np.float64)
    out = {"rows": int(len(sa))}

    key = ["site", "recorder", "t"]
    out["duplicate_site_recorder_t"] = int(sa.duplicated(key).sum())
    out["duplicate_site_t"] = int(sa.duplicated(["site", "t"]).sum())
    out["duplicate_full_band_vectors"] = int(sa.duplicated(C.TOL_COLUMNS).sum())
    out["inf_cells"] = int(np.isinf(L).sum())
    out["nan_cells_frac"] = float(np.isnan(L).mean())
    out["rows_all25_nan"] = int(np.isnan(L).all(1).sum())
    out["rows_partial_nan"] = int((np.isnan(L).any(1) & ~np.isnan(L).all(1)).sum())
    fin = L[np.isfinite(L)]
    out["level_min"], out["level_max"] = float(fin.min()), float(fin.max())
    out["cells_le_0dB"] = int((fin <= 0).sum())
    out["dur_counts_top"] = {str(k): int(v) for k, v in sa["dur"].value_counts().head(8).items()}
    # Resolution of stored values (0.1 dB rounding check).
    frac = np.abs(fin * 10 - np.round(fin * 10))
    out["frac_cells_on_0p1dB_grid"] = float((frac < 1e-3).mean())

    # Per recorder summary.
    rows = []
    for (site, rec), g in sa.groupby(["site", "recorder"], sort=True):
        Lg = g[C.TOL_COLUMNS].to_numpy(np.float64)
        t = g["t"].sort_values()
        dt = t.diff().dt.total_seconds().dropna()
        rows.append({
            "site": site, "recorder": rec, "rows": len(g),
            "first": t.iloc[0], "last": t.iloc[-1],
            "days_span": (t.iloc[-1] - t.iloc[0]).total_seconds() / 86400,
            "frac_dt_60s": float((dt.between(59, 61)).mean()),
            "n_gaps_gt_2min": int((dt > 120).sum()),
            "dur_ne_60_frac": float((g["dur"] != 60).mean()),
            "nan_frac_25band": float(np.isnan(Lg).mean()),
            "rows_any_nan": int(np.isnan(Lg).any(1).sum()),
            "median_level_db": float(np.nanmedian(Lg)),
            "median_31Hz": float(np.nanmedian(Lg[:, 0])),
            "median_1kHz": float(np.nanmedian(Lg[:, 15])),
            "median_7.9kHz": float(np.nanmedian(Lg[:, 24])),
            "p99_minus_p1_broadband": float(np.subtract(*np.nanpercentile(
                io.energy_to_db(np.nansum(io.db_to_energy(Lg), 1)), [99, 1]))),
            "nominal_fs": int(g["sample_rate_hz"].iloc[0]),
            "qc_finite_frac": float(g["qc_25band_finite"].mean()),
        })
    rec = pd.DataFrame(rows)
    rec.to_csv(TABLES / "sa_recorder_summary.csv", index=False)

    # Per-band missingness by recorder.
    miss = sa.groupby("recorder")[C.TOL_COLUMNS].apply(lambda d: d.isna().mean()).round(4)
    miss.to_csv(TABLES / "sa_band_missingness_by_recorder.csv")

    # Test summary for comparison.
    test = io.load_test()
    cube = io.table_to_cube(test)
    tmin = np.isnan(cube).all(2)
    out["test"] = {
        "rows": int(len(test)), "nan_cell_frac": float(np.isnan(cube).mean()),
        "partial_nan_minutes": int((np.isnan(cube).any(2) & ~tmin).sum()),
        "missing_minutes_per_window": {str(k): int(v) for k, v in pd.Series(tmin.sum(1)).value_counts().sort_index().items()},
        "missing_by_minute_position": np.round(tmin.mean(0), 4).tolist(),
        "level_min": float(np.nanmin(cube)), "level_max": float(np.nanmax(cube)),
        "frac_on_0p1dB_grid": float((np.abs(cube[np.isfinite(cube)] * 10 - np.round(cube[np.isfinite(cube)] * 10)) < 1e-3).mean()),
    }
    (TABLES / "audit_summary.json").write_text(json.dumps(out, indent=2, default=str))

    # Figures: band median spectra per recorder vs test.
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for (site, recn), g in sa.groupby(["site", "recorder"]):
        ax[0].plot(C.BAND_CENTRES_HZ, np.nanmedian(g[C.TOL_COLUMNS].to_numpy(float), 0), lw=1, alpha=.8,
                   label=f"{site} | {recn.split('_')[0]}")
    ax[0].plot(C.BAND_CENTRES_HZ, np.nanmedian(cube, (0, 1)), "k", lw=3, label="TEST (median)")
    ax[0].set_xscale("log"); ax[0].set_xlabel("Band centre (Hz)"); ax[0].set_ylabel("Median band level (source dB)")
    ax[0].set_title("Median spectra: SA recorders vs test"); ax[0].legend(fontsize=6, ncol=2)
    bb_sa = io.energy_to_db(np.nansum(io.db_to_energy(L), 1))
    bb_te = io.energy_to_db(np.nansum(io.db_to_energy(cube), 2)).ravel()
    ax[1].hist(bb_sa[np.isfinite(bb_sa) & (bb_sa > 0)], bins=200, density=True, alpha=.5, label="SA minutes")
    ax[1].hist(bb_te[np.isfinite(bb_te) & (bb_te > 0)], bins=200, density=True, alpha=.5, label="Test minutes")
    ax[1].set_xlabel("25-band summed level (dB, energy sum)"); ax[1].legend(); ax[1].set_title("Broadband (31.6 Hz-7.9 kHz) level")
    fig.tight_layout(); fig.savefig(C.FIGURES / "eda_spectra_sa_vs_test.png", dpi=130); plt.close(fig)
    print(json.dumps(out, indent=1, default=str)[:3000])
    print(rec.to_string())


if __name__ == "__main__":
    main()
