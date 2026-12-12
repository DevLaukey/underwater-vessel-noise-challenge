"""Round 21: raw accuracy of exact_v4's vessel share on simulated windows (no training).

Usage: V3_CHAN_DEG=3 python -m src.analysis.r21_exact_eval [variant] [n]
Compares x4_share with y and with matcher_v3's raw shares (same windows), by y band, and times it.
"""
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4, matcher_v3
from src.synth import dataset


def _chunk(X):
    from src.models import round9_match
    lib = round9_match.Library()
    out = []
    for W in X:
        t = time.time()
        out.append(exact_v4.features(W, lib) + matcher_v3.features(W, lib) + [time.time() - t])
    return out


def main(variant="m19", n=120):
    n = int(n)
    d = dataset.load(variant, 2000)
    rng = np.random.default_rng(C.SEED + 21)
    idx = np.sort(rng.choice(len(d["y"]), n, replace=False))
    X, y = d["X"][idx].astype(float), d["y"][idx]
    jobs = 11
    parts = Parallel(n_jobs=jobs)(delayed(_chunk)(X[i::jobs]) for i in range(jobs))
    F = np.empty((n, len(exact_v4.FEATURE_NAMES) + len(matcher_v3.FEATURE_NAMES) + 1))
    for i in range(jobs):
        F[i::jobs] = parts[i]
    names = exact_v4.FEATURE_NAMES + matcher_v3.FEATURE_NAMES + ["sec"]
    col = {k: F[:, j] for j, k in enumerate(names)}
    edges = [(-1, 1e-9), (1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]
    rep = dict(variant=variant, n=n, v3_deg=matcher_v3.CHAN_DEG, kc=exact_v4.KC, top=exact_v4.TOP,
               sec_per_window=round(float(col["sec"].mean()), 1))
    for k in ("x4_share", "x4_share_allv", "v3_share_vessel", "v3_soft_share"):
        p = np.clip(col[k], 0, 1)
        rep[k] = dict(rmse=round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
                      by_y={f"{a:g}-{b:g}": round(float(np.sqrt(np.mean((p[(y > a) & (y <= b)] - y[(y > a) & (y <= b)]) ** 2))), 4)
                            for a, b in edges if ((y > a) & (y <= b)).any()})
    print(json.dumps(rep, indent=1), flush=True)
    tag = f"round21_exact_eval_{variant}_d{matcher_v3.CHAN_DEG}"
    (C.REPORTS / "tables" / f"{tag}.json").write_text(json.dumps(rep, indent=1))
    np.save(C.INTERIM / f"{tag}.npy", np.c_[idx, y, F])


if __name__ == "__main__":
    main(*sys.argv[1:3])
