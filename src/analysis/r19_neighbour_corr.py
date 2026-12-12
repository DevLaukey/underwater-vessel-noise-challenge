"""Label-free: median correlation of 25-band dB profiles between consecutive minutes, per window.
Reported on the board (thread 35936): Test about 0.84 median, SA backgrounds about 0.99."""
import json

import numpy as np

from src import config as C
from src.data import io
from src.synth import dataset


def per_window(X, lin=False):
    out = np.full(len(X), np.nan)
    for i, W in enumerate(X):
        obs = np.isfinite(W).all(1)
        r = [np.corrcoef(W[m], W[m + 1])[0, 1] for m in range(len(W) - 1) if obs[m] and obs[m + 1]]
        if r:
            out[i] = np.median(r)
    return out


def summ(v):
    v = v[np.isfinite(v)]
    return dict(n=len(v), median=round(float(np.median(v)), 3), q10=round(float(np.percentile(v, 10)), 3),
                frac_lt_0_8=round(float(np.mean(v < 0.8)), 3))


def main():
    rng = np.random.default_rng(19)
    rep = {"test": summ(per_window(io.table_to_cube(io.load_test())))}
    bg = dataset.load_sources()[0]
    rep["sa_backgrounds"] = summ(per_window(bg[rng.choice(len(bg), 3000, replace=False)]))
    for v in ["m11", "m13", "m17", "m17_alt"]:
        d = dataset.load(v, 2000)
        s = rng.choice(len(d["y"]), 3000, replace=False)
        rep[v] = summ(per_window(d["X"][s].astype(float)))
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / "round19_neighbour_corr.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
