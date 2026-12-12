"""Round 22: recall of the true DISTRACTOR (background-class) clip among matcher_v3's per-clip
background candidates, on vessel-free simulated windows whose distractor produced an event.

Usage: V3_CHAN_DEG=3 python -m src.analysis.r22_bg_recall [variant] [n] [jobs]
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import matcher_v3
from src.synth import dataset, minute_sim


def chunk(seed, n, variant):
    from src.models import round9_match
    lib = round9_match.Library()
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = dataset.load_sources()
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    out, tries = [], 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        p = {}
        c, dc = int(rng.choice(vpool)), int(rng.choice(dpool))
        W, y, pres, _ = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[dc], p)
        if pres or "Td" not in p or p["Dc"].sum() == 0:
            continue
        D = p["Dc"].sum(1); B = p["Bc"].sum(1)
        ev, _, _ = matcher_v3.analyse(W, lib)
        hit = [e for e in ev if D[e["minute"]] > 0]
        if not hit:
            continue
        e = max(hit, key=lambda e: e["energy"])
        r = e["cand_bg_clip"].index(dc) if dc in e["cand_bg_clip"] else -1
        out.append(dict(rank=r, snr_db=float(10 * np.log10(D[e["minute"]] / max(B[e["minute"]], 1e-30))),
                        best_kind_v=e["kind"] == "vessel"))
    return out


def main(variant="m19", n=320, jobs=8):
    n, jobs = int(n), int(jobs)
    rows = [r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2400 + i, n // jobs, variant) for i in range(jobs)) for r in part]
    rk = np.array([r["rank"] for r in rows]); snr = np.array([r["snr_db"] for r in rows])
    rep = dict(variant=variant, n=len(rows), matcher_best_is_vessel=round(float(np.mean([r["best_kind_v"] for r in rows])), 3))
    for name, m in [("all", snr > -99), ("snr>=0", snr >= 0), ("snr<0", snr < 0)]:
        rep[f"recall_{name}"] = dict(n=int(m.sum()), **{f"top{K}": round(float(((rk >= 0) & (rk < K))[m].mean()), 3) for K in (1, 2, 4, 8, 16)})
    print(json.dumps(rep, indent=1), flush=True)
    (C.REPORTS / "tables" / f"round22_bg_recall_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
