"""Round 22c: would an exhaustive clip search fix x4's clip misses and false vessels?

Simulated windows (same generator as r22_x4_diag). For the top matcher_v3 event on a minute where
the vessel (or, on vessel-free windows, the distractor) is active, every clip of the library (509
vessel + 16 background recordings) is scored with exact_v4.rank_grid (best placement covering
the event minute). Reports the rank of the true clip among all clips of its kind, whether the
best-scoring kind matches the truth, and seconds per event.

Usage: V3_CHAN_DEG=3 python -m src.analysis.r22_exhaustive [variant] [n] [jobs]
"""
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4, matcher_v3
from src.synth import dataset, minute_sim


def clip_scores(M, obs, lib, ids, k):
    s = np.full(len(ids), np.inf)
    for i, c in enumerate(ids):
        P, m0 = exact_v4.placements(lib.clips[c].astype(float), k)
        if len(P):
            s[i] = exact_v4.rank_grid(M, obs, P, m0).min()
    return s


def chunk(seed, n, variant):
    from src.models import round9_match
    lib = round9_match.Library()
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = dataset.load_sources()
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    vids = np.flatnonzero(~np.isin(np.arange(len(lib.clips)), dpool))
    out = []
    for _ in range(n):
        p = {}
        c, dc = int(rng.choice(vpool)), int(rng.choice(dpool))
        W, y, pres, snr = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[dc], p)
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        ev, _, _ = matcher_v3.analyse(W, lib)
        tv = p["Tv"].sum(1) > 0 if pres and "Tv" in p else np.zeros(C.N_MINUTES, bool)
        td = (p["Dc"].sum(1) > 0) if "Dc" in p else np.zeros(C.N_MINUTES, bool)
        kind = "v" if y > 0 else "d"
        act = tv if kind == "v" else (td & ~tv)
        evs = sorted([e for e in ev if act[e["minute"]]], key=lambda e: -e["energy"])
        if not evs:
            continue
        e = evs[0]
        t0 = time.time()
        sv = clip_scores(M, obs, lib, vids, e["minute"])
        sd = clip_scores(M, obs, lib, dpool, e["minute"])
        dt = time.time() - t0
        true = c if kind == "v" else dc
        pool_s, ids = (sv, vids) if kind == "v" else (sd, dpool)
        rank = int((pool_s < pool_s[list(ids).index(true)]).sum())
        mr = lambda L, cl: (L.index(cl) if cl in L else -1)
        out.append(dict(kind=kind, y=float(y), snr=float(snr), rank=rank, best_kind="v" if sv.min() < sd.min() else "d",
                        matcher_rank=mr(e["cand_v_clip"] if kind == "v" else e["cand_bg_clip"], true),
                        margin=float(np.log(sd.min() / sv.min())), sec=dt))
    return out


def main(variant="m19", n=96, jobs=12):
    n, jobs = int(n), int(jobs)
    rows = [r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2600 + i, n // jobs, variant) for i in range(jobs)) for r in part]
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(C.REPORTS / "tables" / f"round22_exhaustive_{variant}_rows.csv", index=False)
    rep = {"variant": variant, "n": len(d), "sec_per_event": round(float(d.sec.mean()), 1)}
    for k in ("v", "d"):
        s = d[d.kind == k]
        if not len(s):
            continue
        r = {"n": len(s), "kind_correct": round(float((s.best_kind == k).mean()), 3)}
        for t in (1, 3, 10):
            r[f"exh_top{t}"] = round(float((s["rank"] < t).mean()), 3)
            r[f"matcher_top{t}"] = round(float(((s.matcher_rank >= 0) & (s.matcher_rank < t)).mean()), 3)
        if k == "v":
            for nm, m in (("y<0.1", s.y < 0.1), ("y>=0.1", s.y >= 0.1)):
                r[nm] = {"n": int(m.sum()), "exh_top1": round(float((s["rank"][m] < 1).mean()), 3),
                         "exh_top10": round(float((s["rank"][m] < 10).mean()), 3),
                         "matcher_top10": round(float(((s.matcher_rank[m] >= 0) & (s.matcher_rank[m] < 10)).mean()), 3)}
        rep[k] = r
    print(json.dumps(rep, indent=1), flush=True)
    (C.REPORTS / "tables" / f"round22_exhaustive_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
