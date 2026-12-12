"""Round 22d: on vessel windows, is x4's chosen vessel template beaten by the TRUE excerpt under
x4's own fit (exact_v4.fit_multi, deg 2)? true better -> search failure; true worse -> fit-model failure.
Usage: V3_CHAN_DEG=3 python -m src.analysis.r22_truefit [variant] [n] [jobs]"""
import json, sys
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
    while len(out) < n and tries < 20 * n:
        tries += 1
        p = {}
        c, dc = int(rng.choice(vpool)), int(rng.choice(dpool))
        W, y, pres, snr = minute_sim.simulate_one(bg[rng.choice(full)], clips[c], rng, cfg, clips[dc], p)
        if not pres or y < 0.05:
            continue
        tr = {}
        r = exact_v4.analyse(W, lib, tr)
        if not tr["res"]:
            continue
        obs = np.isfinite(W).all(1)
        M = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
        tv = p["Tv"].sum(1) > 0
        cost, sv, lab, E = tr["res"][0]
        # Replace the template of the event on the vessel's peak-active minute by the true excerpt.
        vi = [i for i, e in enumerate(tr["ev"]) if tv[e["minute"]]]
        if not vi:
            continue
        i0 = max(vi, key=lambda i: tr["ev"][i]["energy"])
        Ts = [p["Tv"] if i == i0 else tr["tmpl"][i][lab[i]] for i in range(len(lab))]
        labt = tuple("v" if i == i0 else lab[i] for i in range(len(lab)))
        Et, ct = exact_v4.fit_multi(M, obs, Ts)
        svt = sum(x for x, k in zip(Et, labt) if k == "v") / tr["tot"]
        out.append(dict(y=float(y), x4=float(r["share"]), cost=float(cost), cost_true=float(ct), share_true=float(svt),
                        chose_v=lab[i0] == "v"))
    return out


def main(variant="m19", n=96, jobs=12):
    n, jobs = int(n), int(jobs)
    import pandas as pd
    d = pd.DataFrame([r for part in Parallel(n_jobs=jobs)(delayed(chunk)(C.SEED + 2700 + i, n // jobs, variant) for i in range(jobs)) for r in part])
    d.to_csv(C.REPORTS / "tables" / f"round22_truefit_{variant}_rows.csv", index=False)
    rm = lambda a: round(float(np.sqrt(np.mean((np.clip(a, 0, 1) - d.y) ** 2))), 4)
    rep = dict(variant=variant, n=len(d), true_cost_lower=round(float((d.cost_true < d.cost).mean()), 3),
               med_log10_true_over_chosen=round(float(np.median(np.log10(d.cost_true / d.cost))), 3),
               rmse_x4=rm(d.x4), rmse_true_template=rm(d.share_true),
               rmse_true_template_loud=round(float(np.sqrt(np.mean((d.share_true[d.y >= 0.2] - d.y[d.y >= 0.2]) ** 2))), 4),
               rmse_x4_loud=round(float(np.sqrt(np.mean((d.x4[d.y >= 0.2] - d.y[d.y >= 0.2]) ** 2))), 4))
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / f"round22_truefit_{variant}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
