"""Round 18 (label-free): structure of the per-excerpt 'relative acoustic channel' on test.

For loud events detected in all 25 bands (peak minute, v3 detection rules), take the best
library entry after an offset + tilt fit and keep the 25-band dB residual. PCA of the residuals
shows how many smooth components the organisers' channel needs beyond gain and tilt. References:
flat-channel sim (residual = background noise and clip mismatch) and m17 (our channel model).
"""
import json
import os
import sys
from dataclasses import replace

import numpy as np

from src import config as C
from src.data import io
from src.models import round9_match
from src.synth import minute_dataset, minute_sim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r18_fullprobe import peak_event  # noqa: E402

X_LOG = round9_match.X_LOG


def residuals(X, lib, snr_min=10.0):
    A = np.c_[np.ones(C.N_BANDS), X_LOG]
    out = []
    for W in X:
        e_db, w, snr = peak_event(W)
        if snr < snr_min or w.sum() < C.N_BANDS:
            continue
        D = e_db[None, :] - lib.L
        coef, *_ = np.linalg.lstsq(A, D.T, rcond=None)
        R = D - (A @ coef).T
        j = int(np.argmin((R ** 2).mean(1)))
        out.append(R[j])
    return np.array(out)


def summarise(R):
    Rc = R - R.mean(0)
    s = np.linalg.svd(Rc, full_matrices=False)
    var = s[1] ** 2 / (s[1] ** 2).sum()
    return dict(n=len(R), rms_median=round(float(np.median(np.sqrt((R ** 2).mean(1)))), 3),
                mean_residual_db=np.round(R.mean(0), 2).tolist(),
                var_explained_top5=np.round(var[:5], 3).tolist(),
                pc1=np.round(s[2][0], 2).tolist(), pc2=np.round(s[2][1], 2).tolist(), pc3=np.round(s[2][2], 2).tolist())


def main():
    lib = round9_match.Library()
    rep = {"test": summarise(residuals(io.table_to_cube(io.load_test()), lib))}
    base = minute_sim.VARIANTS["m17"]
    for name, cfg in [("flat", replace(base, tilt_sd_db_per_decade=0.0, ripple_db=0.0, p_lowcut=0.0)), ("m17", base)]:
        X = minute_dataset.generate("m17", 80, seed=C.SEED + 1819, cfg=cfg)["X"].astype(float)
        rep[name] = summarise(residuals(X, lib))
        print(name, "done", flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n", "rms_median", "var_explained_top5")} for k, v in rep.items()}, indent=1))
    (C.REPORTS / "tables" / "round18_channel_pca.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
