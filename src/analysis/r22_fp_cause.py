"""Round 22: why does x4 call a vessel on vessel-free windows? For vessel-free simulated windows
with a distractor, compare fit costs (exact_v4.fit_multi, deg 2, all found events):
  chosen  = x4's best labeling;  best_d = best all-uncounted labeling x4 found;
  true_d  = the TRUE distractor template (minute_sim trace) in place of x4's template for the
            distractor event (other events keep x4's d templates).
true_d << best_d -> placement search failure; true_d ~ chosen -> intrinsic ambiguity.

Usage: V3_CHAN_DEG=3 python -m src.analysis.r22_fp_cause [variant] [n] [jobs]
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.models import exact_v4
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
        tr = {}
        r = exact_v4.analyse(W, lib, tr)
        ev = tr["ev"]
        D = p["Dc"].sum(1)
        di = [i for i, e in enumerate(ev) if D[e["minute"]] > 0]
        if not di:
            continue
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        res = tr["res"]
        chosen = res[0]
        best_d = min((x for x in res if "v" not in x[2]), key=lambda x: x[0], default=None)
        Ts = [p["Td"] if i == di[0] else tr["tmpl"][i].get("d", tr["tmpl"][i].get("v")) for i in range(len(ev))]
        _, true_d = exact_v4.fit_multi(M, obs, Ts)
        out.append(dict(fp="v" in chosen[2], share=float(r["share"]), chosen=float(chosen[0]),
                        best_d=float(best_d[0]) if best_d else np.nan, true_d=float(true_d),
                        snr_db=float(10 * np.log10(D.max() / max(p["Bc"].sum(1)[np.argmax(D)], 1e-30)))))
    return out


def main(variant="m19", n=240, jobs=8):
    n, jobs = int(n), int(jobs)
    rows = [r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2500 + i, n // jobs, variant) for i in range(jobs)) for r in part]
    import pandas as pd
    d = pd.DataFrame(rows)
    d.to_csv(C.REPORTS / "tables" / f"round22_fp_cause_{variant}_rows.csv", index=False)
    rep = dict(variant=variant, n=len(d), fp_rate=round(float(d.fp.mean()), 3))
    for name, m in [("fp", d.fp), ("not_fp", ~d.fp)]:
        s = d[m]
        rep[name] = dict(n=int(m.sum()),
                         true_d_beats_chosen=round(float((s.true_d < s.chosen).mean()), 3),
                         true_d_beats_best_d=round(float((s.true_d < s.best_d).mean()), 3),
                         med_log_ratio_best_d_over_true_d=round(float(np.nanmedian(np.log10(s.best_d / s.true_d))), 3),
                         med_log_ratio_chosen_over_true_d=round(float(np.nanmedian(np.log10(s.chosen / s.true_d))), 3),
                         med_snr_db=round(float(s.snr_db.median()), 1))
    print(json.dumps(rep, indent=1), flush=True)
    (C.REPORTS / "tables" / f"round22_fp_cause_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
