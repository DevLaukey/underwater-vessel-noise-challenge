"""Label-free: clip repetition within a window, by fit quality and strength, test vs simulation."""
import importlib.util
import itertools
import json
import os
import sys

import numpy as np

from src import config as C
from src.data import io
from src.models import round9_match
from src.synth import dataset, minute_sim, minute_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r17_diag import run


def stats(res, rms, snr):
    out = {}
    N = len(res)
    for kind in ["vessel", "background"]:
        w2 = same = 0
        for ev, _, _ in res:
            g = [e for e in ev if e["kind"] == kind and e["peak_rms"] <= rms and e["peak_snr_db"] >= snr]
            if len(g) >= 2:
                w2 += 1
                same += any(a["clip"] == b["clip"] for a, b in itertools.combinations(g, 2))
        w1 = sum(any(e["kind"] == kind and e["peak_rms"] <= rms and e["peak_snr_db"] >= snr for e in ev) for ev, _, _ in res)
        out[kind] = dict(pct_ge1=round(100 * w1 / N, 1), pct_ge2=round(100 * w2 / N, 1), same=round(same / max(w2, 1), 3), n2=w2)
    return out


def main():
    sets = {"test": run(io.table_to_cube(io.load_test()))}
    rng = np.random.default_rng(7)
    for v in ["m11", "m11_alt", "m13"]:
        d = dataset.load(v, 2000)
        sets[v] = run(d["X"][rng.choice(len(d["y"]), 4000, replace=False)].astype(float))
    # Reference: same simulator with a single excerpt per window (fine_parts=(1,0,0)).
    from dataclasses import replace
    cfg = replace(minute_sim.VARIANTS["m11"], fine_parts=(1.0, 0.0, 0.0))
    d = minute_dataset.generate("m11", 160, seed=C.SEED + 171, cfg=cfg)
    sets["m11_single"] = run(d["X"].astype(float))
    rep = {}
    for rms, snr in [(1.2, 0), (1.0, 6), (0.8, 8), (0.6, 10)]:
        rep[f"rms<={rms},snr>={snr}"] = {k: stats(r, rms, snr) for k, r in sets.items()}
    print(json.dumps(rep, indent=0))
    (C.REPORTS / "tables" / "round17_pairs.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
