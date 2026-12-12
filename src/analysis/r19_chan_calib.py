"""Label-free calibration of the smooth (Legendre) channel: match test's library-fit rms vs polynomial degree."""
import json
import os
import sys
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.data import io

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEG = [1, 2, 3, 4, 5, 6]


def profile(X):
    from r19_absorption import fit, X_LOG
    from r18_fullprobe import peak_event
    from src.models import round9_match
    lib = round9_match.Library()
    res = {d: [] for d in DEG}
    for W in X:
        e, w, snr = peak_event(W)
        if snr < 10 or w.sum() < 16:
            continue
        for d in DEG:
            res[d].append(fit(lib.L, e, w, [X_LOG ** k for k in range(d + 1)])[0])
    return [round(float(np.median(res[d])), 3) for d in DEG], [round(float(np.percentile(res[d], 10)), 3) for d in DEG], len(res[1])


def sim_profile(name, sd):
    from src.synth import minute_dataset, minute_sim
    cfg = replace(minute_sim.VARIANTS["m17"], chan_poly_sd=tuple(sd))
    X = minute_dataset.generate("m17", 50, seed=C.SEED + 1902, cfg=cfg)["X"].astype(float)
    return name, profile(X)


TAIL = [1.1 * 0.85 ** k for k in range(2, 12)]
CANDS = {"b18_14": [1.8, 1.4] + TAIL, "b22_16": [2.2, 1.6] + TAIL, "b26_14": [2.6, 1.4] + TAIL, "b20_20": [2.0, 2.0] + TAIL}


def main():
    out = {"test": json.loads((C.REPORTS / "tables" / "round19_chan_calib.json").read_text())["test"]}
    for name, p in Parallel(n_jobs=len(CANDS))(delayed(sim_profile)(k, v) for k, v in CANDS.items()):
        out[name] = p
    for k, (med, q10, n) in out.items():
        err = "" if k == "test" else "  dist %.3f" % np.sqrt(np.mean((np.array(med) - np.array(out["test"][0])) ** 2))
        print("%-6s n %4d med %s q10 %s%s" % (k, n, med, q10, err))
    (C.REPORTS / "tables" / "round19_chan_calib3.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
