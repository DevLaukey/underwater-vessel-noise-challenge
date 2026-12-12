"""Label-free: does a seawater-absorption term (Thorp, dB per unit range) improve library fits of
loud test events beyond offset + tilt, more than on our simulations (which have no absorption)?"""
import json
import os
import sys

import numpy as np

from src import config as C
from src.data import io
from src.models import round9_match
from src.synth import dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r18_fullprobe import peak_event  # noqa: E402

f_khz = C.BAND_CENTRES_HZ / 1000.0
THORP = 0.11 * f_khz**2 / (1 + f_khz**2) + 44 * f_khz**2 / (4100 + f_khz**2) + 2.75e-4 * f_khz**2 + 0.003  # dB/km
X_LOG = round9_match.X_LOG


def fit(L, e_db, w, basis):
    D = e_db[w][None, :] - L[:, w]
    A = np.c_[[b[w] for b in basis]].T
    coef, *_ = np.linalg.lstsq(A, D.T, rcond=None)
    R = D - (A @ coef).T
    rms = np.sqrt((R ** 2).mean(1)); j = int(np.argmin(rms))
    return float(rms[j]), coef[:, j], R[j]


def run(X, lib, snr_min=10.0):
    one = np.ones(C.N_BANDS)
    rows = []
    for W in X:
        e_db, w, snr = peak_event(W)
        if snr < snr_min or w.sum() < 12 or not w[-6:].any():
            continue
        r2, c2, _ = fit(lib.L, e_db, w, [one, X_LOG])
        r3, c3, _ = fit(lib.L, e_db, w, [one, X_LOG, -THORP])
        rows.append((r2, r3, c3[2]))           # c3[2] = fitted range in km (positive = absorption)
    return np.array(rows)


def summ(a):
    return dict(n=len(a), rms_tilt_med=round(float(np.median(a[:, 0])), 3), rms_abs_med=round(float(np.median(a[:, 1])), 3),
                rel_gain_med=round(float(np.median(1 - a[:, 1] / a[:, 0])), 3),
                range_km_q=[round(float(x), 2) for x in np.percentile(a[:, 2], [10, 25, 50, 75, 90])])


def main():
    lib = round9_match.Library()
    rep = {"test": summ(run(io.table_to_cube(io.load_test()), lib))}
    rng = np.random.default_rng(5)
    for v in ["m11", "m17", "m17_alt"]:
        d = dataset.load(v, 2000); s = rng.choice(len(d["y"]), 3000, replace=False)
        rep[v] = summ(run(d["X"][s].astype(float), lib))
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / "round19_absorption.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
