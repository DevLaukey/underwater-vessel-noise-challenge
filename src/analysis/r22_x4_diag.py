"""Round 22: where does exact_v4 (x4) lose accuracy? Simulated m19 windows with full ground truth.

Per window: x4 share vs y, and the failure type, in pipeline order:
  missed     vessel present, no x4 event on a vessel-active minute
  clip_miss  a vessel event exists but the true vessel clip is not in its cand_v[:KC]
  label      events found and clip in candidates, but the chosen labeling differs from the true one
  ok         labeling correct (remaining error = template placement / channel / energy fit)
  absent     no vessel (y = 0); split by whether x4 labeled anything 'v'
Also the share under the TRUE labeling of the found events (labeling oracle), so the cost of
labeling mistakes is measured directly. Event truth: an event's minute is vessel-active if Tv > 0 there.

Usage: V3_CHAN_DEG=3 python -m src.analysis.r22_x4_diag [variant] [n] [jobs]
"""
import json
import os
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4, matcher_v3
from src.synth import dataset, minute_sim


SUFFIX = ("" if exact_v4.CAND == "entry" else f"_clip{exact_v4.KCV}_{exact_v4.KCB}") + os.environ.get("R22_TAG", "") + (f"_{exact_v4.BG}_k{exact_v4.DEG}" if exact_v4.BG != "const" or exact_v4.DEG != 2 else "") + ("_dall" if exact_v4.D_ALL else "")


def chunk(seed, n, variant):
    from src.models import round9_match
    lib = round9_match.Library()
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = dataset.load_sources()
    cfg = minute_sim.VARIANTS[variant]
    rng = np.random.default_rng(seed)
    full = np.flatnonzero(np.isfinite(bg[:, :, 0]).all(1))
    vpool = np.array([c for c in vessel if len(clips[c]) >= 30])
    dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    out = []
    for _ in range(n):
        p = {}
        c, dc = int(rng.choice(vpool)), int(rng.choice(dpool))
        W, y, pres, snr = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[dc], p)
        tr = {}
        x4 = exact_v4.analyse(W, lib, tr)["share"]
        tv = p["Tv"].sum(1) > 0 if pres and "Tv" in p else np.zeros(C.N_MINUTES, bool)
        td = (p["Td"].sum(1) > 0) & (p["Dc"].sum(1) > 0) if "Td" in p else np.zeros(C.N_MINUTES, bool)
        ev = tr["ev"]
        truth = tuple("v" if tv[e["minute"]] else "d" for e in ev)
        cl = lambda e: e["cand_v_clip"] if exact_v4.CAND == "clip" else e["cand_v"]
        ranks = [cl(e).index(c) if c in cl(e) else -1 for e in ev]
        oracle = next((r[1] for r in tr["res"] if r[2] == truth), None)
        chosen = tr["res"][0][2] if tr["res"] else ()
        if not pres or y == 0:
            cat = "absent_fp" if "v" in chosen else "absent_ok"
        elif not any(truth[i] == "v" for i in range(len(ev))):
            cat = "missed"
        elif not any(truth[i] == "v" and 0 <= ranks[i] < (exact_v4.KCV if exact_v4.CAND == "clip" else exact_v4.KC) for i in range(len(ev))):
            cat = "clip_miss"
        elif chosen != truth:
            cat = "label"
        else:
            cat = "ok"
        out.append(dict(y=float(y), x4=float(x4), cat=cat, oracle=None if oracle is None else float(oracle),
                        snr=float(snr), n_ev=len(ev), dist=bool(td.any()), dist_ev=bool(any(td[e["minute"]] and not tv[e["minute"]] for e in ev)),
                        rank=min([r for r, t in zip(ranks, truth) if t == "v" and r >= 0], default=-1),
                        truth="".join(truth), tot=float(tr["tot"]),
                        res=json.dumps([[float(r[0]), float(r[1]), "".join(r[2]), [float(x) for x in r[3]]] for r in tr["res"]])))
    return out


def main(variant="m19", n=400, jobs=8):
    n, jobs = int(n), int(jobs)
    rows = [r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2200 + i, n // jobs, variant) for i in range(jobs)) for r in part]
    y = np.array([r["y"] for r in rows]); x4 = np.clip([r["x4"] for r in rows], 0, 1)
    se = (x4 - y) ** 2
    cats = np.array([r["cat"] for r in rows])
    orc = np.array([np.nan if r["oracle"] is None else r["oracle"] for r in rows])
    orc_or_x4 = np.clip(np.where(np.isfinite(orc), orc, x4), 0, 1)
    rep = dict(variant=variant, n=len(y), cand=exact_v4.CAND, kc=exact_v4.KC, kcv=exact_v4.KCV, kcb=exact_v4.KCB, rmse_x4=round(float(np.sqrt(se.mean())), 4),
               rmse_label_oracle=round(float(np.sqrt(((orc_or_x4 - y) ** 2).mean())), 4), by_cat={})
    for k in ["absent_ok", "absent_fp", "missed", "clip_miss", "label", "ok"]:
        m = cats == k
        if m.any():
            rep["by_cat"][k] = dict(n=int(m.sum()), frac=round(float(m.mean()), 3), rmse=round(float(np.sqrt(se[m].mean())), 4),
                                    sse_share=round(float(se[m].sum() / se.sum()), 3), mean_y=round(float(y[m].mean()), 3),
                                    bias=round(float((x4[m] - y[m]).mean()), 4),
                                    rmse_if_true_label=round(float(np.sqrt(((orc_or_x4[m] - y[m]) ** 2).mean())), 4))
    rk = np.array([r["rank"] for r in rows]); pres = y > 0
    rep["true_clip_rank_in_cand_v"] = {f"<{k}": round(float(((rk >= 0) & (rk < k))[pres].mean()), 3) for k in (1, 3, 10, 30)}
    rep["true_clip_rank_in_cand_v"]["anywhere"] = round(float((rk >= 0)[pres].mean()), 3)
    print(json.dumps(rep, indent=1), flush=True)
    (C.REPORTS / "tables" / f"round22_x4_diag_{variant}{SUFFIX}.json").write_text(json.dumps(rep, indent=1))
    import pandas as pd
    pd.DataFrame(rows).to_csv(C.REPORTS / "tables" / f"round22_x4_diag_{variant}{SUFFIX}_rows.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
