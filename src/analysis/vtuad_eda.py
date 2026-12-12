"""Descriptive plots of VTUAD passage band powers. Run: python -m src.analysis.vtuad_eda"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config as C
from src.data import io, sa_windows
from src.synth.vtuad_features import load_segments


def main():
    clips, meta = load_segments()
    rng = np.random.default_rng(0)
    ves = np.flatnonzero(meta.kind == "vessel")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for i in rng.choice(ves, 8, replace=False):
        p = clips[i]
        bb = io.energy_to_db(p.sum(1))
        ax[0].plot(np.arange(len(bb)) * 2 / 60, bb - np.median(bb), lw=.8, label=f"{meta.label[i]} {meta.duration_s[i]:.0f}s")
    ax[0].set_xlabel("minutes"); ax[0].set_ylabel("broadband dB re clip median"); ax[0].legend(fontsize=6)
    ax[0].set_title("VTUAD passage trajectories (2 s)")
    # Peak-to-median dynamic range per clip.
    dr = [np.ptp(np.percentile(io.energy_to_db(clips[i].sum(1)), [10, 90])) for i in ves]
    ax[1].hist(dr, 40); ax[1].set_xlabel("p90 - p10 broadband dB within clip"); ax[1].set_title("Within-passage dynamic range")
    # Spectral shape: band share of energy, VTUAD vessel vs VTUAD background vs SA vs test.
    def shape(Ldb):
        E = io.db_to_energy(Ldb)
        return io.energy_to_db(E / np.nansum(E, -1, keepdims=True))
    sv = np.array([np.median(io.energy_to_db(clips[i] / clips[i].sum(1, keepdims=True)), 0) for i in ves])
    bg = np.flatnonzero(meta.kind == "background")
    sb = np.array([np.median(io.energy_to_db(clips[i] / clips[i].sum(1, keepdims=True)), 0) for i in bg])
    cube, _ = sa_windows.load_bank()
    test = io.table_to_cube(io.load_test())
    f = C.BAND_CENTRES_HZ
    for arr, lab, c in [(sv, "VTUAD vessel clips", "C3"), (sb, "VTUAD background clips", "C2")]:
        ax[2].plot(f, np.median(arr, 0), c, lw=2, label=lab)
        ax[2].fill_between(f, *np.percentile(arr, [10, 90], 0), color=c, alpha=.15)
    ax[2].plot(f, np.nanmedian(shape(cube), (0, 1)), "C0", lw=2, label="SA background windows")
    ax[2].plot(f, np.nanmedian(shape(test), (0, 1)), "k", lw=2, label="Test windows")
    ax[2].set_xscale("log"); ax[2].set_xlabel("Hz"); ax[2].set_ylabel("dB re 25-band total")
    ax[2].set_title("Normalised spectral shape (median, 10-90%)"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.FIGURES / "eda_vtuad_passages.png", dpi=130)
    print("dynamic range median", np.median(dr))


if __name__ == "__main__":
    main()
