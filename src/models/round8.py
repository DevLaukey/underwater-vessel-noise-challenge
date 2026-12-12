"""Round 8: retrain on the test-matched constructions.

The submitted model was trained on `bgaug` (round 2 simulator). Rounds 6-7
built constructions that match the test inputs much better: m3_base (2-minute
excerpts at sub-minute offsets, test-format masking) and m7_bedlow50 (the
same plus the clip's own ambient bed under the excerpts in half the windows,
matching the share of test windows with VTUAD-like floors).

Candidates are trained on a mix of constructions and validated under the
grouped regime (SA site fold AND VTUAD hull fold held out) on each
construction separately. Selection: lowest worst-case RMSE across the
validation constructions. Test inputs are used only for inference.

Run: python -m src.models.round8 data cv final
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.data import io
from src.evaluation import cv, metrics, splits
from src.features import acoustic
from src.inference import submission
from src.models import zoo
from src.synth import dataset, minute_dataset

OUT = C.ARTIFACTS / "round8"
SETS = {"m3_base": 6000, "m7_bedlow50": 3000, "bgaug": 6000}
CANDIDATES = {
    "bgaug": ["bgaug"],                                   # = the submitted model's training data
    "m3": ["m3_base"],
    "m3+bed": ["m3_base", "m7_bedlow50"],
    "m3+bed+bgaug": ["m3_base", "m7_bedlow50", "bgaug"],
}
KEYS = ["y", "present", "bg_fold", "clip_fold", "clip"]


def load(variant, sets=SETS):
    per = sets[variant]
    path = dataset.path_for(variant, per)
    if not path.exists():
        dataset.save(minute_dataset.generate(variant, per), path)
    d = dataset.load(variant, per)
    F, names = cv.feature_cache(d, C.INTERIM / f"feat_{variant}_{per}.npz")
    return {k: d[k] for k in KEYS}, F, names


def concat(parts):
    d = {k: np.concatenate([p[0][k] for p in parts]) for k in KEYS}
    return d, np.concatenate([p[1] for p in parts]), parts[0][2]


def cross_validate(sets=SETS, candidates=CANDIDATES, tag="round8"):
    loaded = {v: load(v, sets) for v in sets}
    names = next(iter(loaded.values()))[2]
    cols = cv.select(names, exclude=("rawnorm",))
    rows = []
    for cand, train_sets in candidates.items():
        td, tF, _ = concat([loaded[v] for v in train_sets])
        # Fit on the training mix's blocks with site fold k AND hull fold k removed,
        # then score the held-out diagonal block (k, k) of every construction.
        oofs = {val: np.full(len(loaded[val][0]["y"]), np.nan) for val in sets}
        for k in range(splits.N_FOLDS):
            tr = (td["bg_fold"] != k) & (td["clip_fold"] != k)
            m = zoo.LGBMRegressor("cross_entropy").fit(tF[tr][:, cols], td["y"][tr])
            for val in sets:
                vd, vF, _ = loaded[val]
                va = (vd["bg_fold"] == k) & (vd["clip_fold"] == k)
                oofs[val][va] = m.predict(vF[va][:, cols])
        for val in sets:
            vd, oof = loaded[val][0], oofs[val]
            ok = np.isfinite(oof)
            rep = metrics.regression_report(vd["y"][ok], oof[ok])
            rows.append({"candidate": cand, "validate_on": val, **rep})
            print(f"{cand:14s} -> {val:12s} rmse {rep['rmse']:.4f} bias {rep['bias']:+.3f}", flush=True)
    tab = pd.DataFrame(rows)
    piv = tab.pivot(index="candidate", columns="validate_on", values="rmse")
    piv["worst"] = piv.max(1); piv["mean"] = piv[list(sets)].mean(1)
    print(piv.round(4).sort_values("worst").to_string())
    tab.to_csv(C.REPORTS / "tables" / f"{tag}_cv.csv", index=False)
    return piv


def final(candidate, sets=SETS, candidates=CANDIDATES, tag="round8"):
    out_dir = C.ARTIFACTS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    d, F, names = concat([load(v, sets) for v in candidates[candidate]])
    cols = cv.select(names, exclude=("rawnorm",))
    feat = [names[i] for i in cols]
    reg = zoo.LGBMRegressor("cross_entropy").fit(F[:, cols], d["y"], d["present"], feat)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(F[:, cols], d["present"].astype(float)), 800)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"candidate": candidate, "train_sets": candidates[candidate],
                                                 "feature_names": feat, "n_train": int(len(d["y"]))}, indent=2))
    test = io.load_test()
    Ft, tnames = acoustic.compute(io.table_to_cube(test))
    idx = [tnames.index(n) for n in feat]
    share = np.clip(reg.b.predict(Ft[:, idx]), 0, 1)
    score = np.clip(clf.predict(Ft[:, idx]), 0, 1)
    out = C.SUBMISSIONS / f"submission_{tag}.csv"
    checks = submission.write(submission.build(test[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    old = pd.read_csv(C.SUBMISSIONS / "submission.csv").set_index(C.ID_COL).loc[test[C.ID_COL]]
    print("written", out, "all checks passed:", checks.get("all_passed"),
          "| mean share", round(float(share.mean()), 3),
          "| corr with first submission", round(float(np.corrcoef(share, old[C.TARGET])[0, 1]), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "cv", "final"])
    ap.add_argument("--candidate", default="m3+bed")
    a = ap.parse_args()
    for s in a.steps:
        {"data": lambda: [load(v) for v in SETS], "cv": cross_validate, "final": lambda: final(a.candidate)}[s]()
