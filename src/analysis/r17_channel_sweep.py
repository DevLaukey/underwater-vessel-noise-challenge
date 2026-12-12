"""Round 17: calibrate the channel spread to test's fitted-tilt statistics (label-free)."""
import json
from dataclasses import replace

import numpy as np

from src import config as C
from src.synth import minute_dataset, minute_sim
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r17_channel import run

TEST = {"rms<=1,snr>=6": (2.1, 1.253), "rms<=0.8,snr>=10": (1.88, 1.152)}


def summ(a):
    rms, snr = a[:, 1].astype(float), a[:, 2].astype(float)
    tilt = np.where(a[:, 0] == "vessel", a[:, 3], a[:, 4]).astype(float)
    err = np.sqrt(a[:, 5].astype(float))
    r = {}
    for lab, m in [("rms<=1,snr>=6", (rms <= 1.0) & (snr >= 6)), ("rms<=0.8,snr>=10", (rms <= 0.8) & (snr >= 10))]:
        t = tilt[m]
        r[lab] = (round(float(1.4826 * np.median(np.abs(t - np.median(t)))), 2), round(float(np.median(err[m])), 3),
                  [round(float(x), 2) for x in np.percentile(t, [10, 90])])
    return r


def main():
    base = minute_sim.VARIANTS["m17"]
    rep = {}
    for tilt, rip, low in [(1.0, 1.5, 0.2), (1.5, 1.5, 0.2), (2.0, 1.5, 0.2), (1.5, 1.0, 0.1), (1.5, 2.0, 0.2)]:
        cfg = replace(base, tilt_sd_db_per_decade=tilt, ripple_db=rip, p_lowcut=low)
        a = run(minute_dataset.generate("m17", 40, seed=C.SEED + 1778, cfg=cfg)["X"].astype(float))
        rep[f"tilt{tilt}_rip{rip}_low{low}"] = summ(a)
        print(f"tilt{tilt}_rip{rip}_low{low}", rep[f"tilt{tilt}_rip{rip}_low{low}"], flush=True)
    print("test (MAD, fit_err)", TEST)
    (C.REPORTS / "tables" / "round17_channel_sweep.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
