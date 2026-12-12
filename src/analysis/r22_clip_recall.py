"""Round 22: recall of the true vessel clip when candidates are ranked per CLIP (best 1-minute
library entry per clip, matcher_v3's peak-minute channel fit) instead of per entry (K_PER_KIND
entries, which collapse to 1-3 clips). Event = the vessel's loudest observed minute in simulation.

Usage: V3_CHAN_DEG=3 python -m src.analysis.r22_clip_recall [variant] [n] [jobs]
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import matcher_v3
from src.synth import dataset, minute_sim

KS = (1, 3, 5, 10, 20, 40, 80)


def chunk(seed, n, variant):
    from src.models import round9_match
    lib = round9_match.Library()
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = dataset.load_sources()
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    vids = np.unique(lib.clip[~lib.is_bg])
    out = []
    while len(out) < n:
        p = {}
        c = int(rng.choice(vpool))
        W, y, pres, snr = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[rng.choice(dpool)], p)
        if not pres or y <= 0:
            continue
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        V = p["Vc"].sum(1); k = int(np.argmax(np.where(obs, V, -1)))
        B = matcher_v3._background(M, obs, np.zeros(C.N_MINUTES, bool))
        E = np.maximum(M[k] - B, 1e-30)
        w = matcher_v3._db(E) - matcher_v3._db(B) >= matcher_v3.MIN_SNR_DB
        if w.sum() < matcher_v3.MIN_BANDS:
            out.append(dict(y=float(y), snr=float(snr), rank=-2, entry_rank=-2)); continue
        _, _, rms = matcher_v3._candidates(lib, matcher_v3._db(E), w)
        per = np.full(lib.clip.max() + 1, np.inf); np.minimum.at(per, lib.clip, rms)
        order = vids[np.argsort(per[vids])]
        rank = int(np.flatnonzero(order == c)[0])
        ev_idx = np.flatnonzero(~lib.is_bg)[np.argsort(rms[~lib.is_bg])[:matcher_v3.K_PER_KIND]]
        out.append(dict(y=float(y), snr=float(snr), rank=rank,
                        entry_rank=int(c in set(lib.clip[ev_idx].tolist())), n_distinct=len(set(lib.clip[ev_idx].tolist()))))
    return out


def main(variant="m19", n=400, jobs=8):
    n, jobs = int(n), int(jobs)
    rows = [r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2300 + i, n // jobs, variant) for i in range(jobs)) for r in part]
    rk = np.array([r["rank"] for r in rows]); y = np.array([r["y"] for r in rows])
    rep = dict(variant=variant, n=len(rows), no_event=round(float((rk == -2).mean()), 3),
               entry_topK_recall=round(float(np.mean([r["entry_rank"] == 1 for r in rows])), 3),
               entry_topK_distinct_clips=round(float(np.mean([r.get("n_distinct", 0) for r in rows if r["rank"] >= 0])), 2))
    for name, m in [("all", np.ones(len(y), bool)), ("y>=0.1", y >= 0.1), ("y<0.1", y < 0.1)]:
        rep[f"clip_recall_{name}"] = {f"top{K}": round(float(((rk >= 0) & (rk < K))[m].mean()), 3) for K in KS}
    print(json.dumps(rep, indent=1), flush=True)
    (C.REPORTS / "tables" / f"round22_clip_recall_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
