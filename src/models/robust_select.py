"""Round 2: worst-case model selection after the 0.640 public leaderboard result.

The first model was selected on one simulator configuration and scored far
worse on the real test. Here every candidate is scored on a *suite* of
held-out scenarios (site AND hull held out, plus construction settings the
model was not trained on), and selected by its worst case. Optional shrinkage
p' = c + lam * (p - c) is evaluated on the same suite.

Only constructed (training-side) data are used; the test set and leaderboard
are not used for any decision.

Run: python -m src.models.robust_select [round3|round4]
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from src import config as C
from src.evaluation import cv, metrics, splits
from src.models import robustness, zoo
from src.synth import dataset

SUITE = ["default", "eval_bgshift", "eval_bgshift_strongchan", "strong_channel", "envelope_only",
         "low_snr", "high_snr", "p30", "p90"]

CANDIDATES = {
    # name: (training variant, excluded feature families)
    "R2_bgaug_all": ("bgaug", ("rawnorm",)),
    "R2_bgaug_nolevel": ("bgaug", ("rawnorm", "level")),
    "R2_bgaug_noshape": ("bgaug", ("rawnorm", "level", "shape")),
    "R2_strong_nolevel": ("bgaug_strong", ("rawnorm", "level")),
    "R2_broad_nolevel": ("broad", ("rawnorm", "level")),
    "R2_broad_noshape": ("broad", ("rawnorm", "level", "shape")),
}
PRED_DIR = C.ARTIFACTS / "round2"
TABLE = C.REPORTS / "tables" / "round2_suite.csv"

# Round 3: whole-clip construction (reports/test_shift_diagnostics.md) added to
# the suite and to the training candidates.
SUITE3 = SUITE + ["eval_whole_clip"]
CANDIDATES3 = {
    "R3_strong_nolevel": ("bgaug_strong", ("rawnorm", "level")),
    "R3_whole_all": ("whole_clip", ("rawnorm",)),
    "R3_whole_nolevel": ("whole_clip", ("rawnorm", "level")),
    "R3_mix_all": ("whole_clip_mix", ("rawnorm",)),
    "R3_mix_nolevel": ("whole_clip_mix", ("rawnorm", "level")),
}
# Round 4: same suite, background bank rebuilt without recorder start-up minutes.
CANDIDATES4 = {
    "R4_bgaug_all": ("bgaug", ("rawnorm",)),
    "R4_strong_nolevel": ("bgaug_strong", ("rawnorm", "level")),
    "R4_mix_all": ("whole_clip_mix", ("rawnorm",)),
    "R4_mix_nolevel": ("whole_clip_mix", ("rawnorm", "level")),
}

# Round 5: HearMyShip-recoloured passages as a second vessel source, in the
# suite (eval_hms) and in training (hms_mix).
SUITE5 = SUITE3 + ["eval_hms"]
CANDIDATES5 = {
    "R5_strong_nolevel": ("bgaug_strong", ("rawnorm", "level")),
    "R5_hms_all": ("hms_mix", ("rawnorm",)),
    "R5_hms_nolevel": ("hms_mix", ("rawnorm", "level")),
}


def ensure_training(variant):
    if not dataset.path_for(variant, 6000).exists():
        dataset.save(dataset.generate(variant, 6000), dataset.path_for(variant, 6000))
    d = dataset.load(variant)
    cv.feature_cache(d, C.INTERIM / f"feat_{variant}_6000.npz")


def predict_suite(name, evals, names, cands=CANDIDATES, pred_dir=PRED_DIR):
    out = pred_dir / f"{name}.npz"
    if out.exists():
        return dict(np.load(out))
    variant, exclude = cands[name]
    ensure_training(variant)
    cols = cv.select(names, exclude=exclude)
    t0 = time.time()
    models = robustness.fold_models(variant, cols, names)
    preds = {}
    for v, (d, F, _) in evals.items():
        p = np.full(len(d["y"]), np.nan)
        for k, m in enumerate(models):
            sel = d["bg_fold"] == k
            p[sel] = m.predict(F[sel][:, cols])
        preds[v] = p
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **preds)
    print(f"{name}: trained+predicted in {time.time() - t0:.0f}s", flush=True)
    return preds


def score(preds, evals, lam=1.0, c=0.0):
    r = {}
    for v, (d, _, _) in evals.items():
        p = np.clip(c + lam * (preds[v] - c), 0, 1)
        r[v] = metrics.regression_report(d["y"], p)["rmse"]
    vals = np.array(list(r.values()))
    r["mean"], r["worst"] = float(vals.mean()), float(vals.max())
    return r


def main(suite=SUITE, cands=CANDIDATES, pred_dir=PRED_DIR, table=TABLE):
    sources = dataset.load_sources()
    evals = {v: robustness.eval_set(v, sources) for v in suite}
    names = evals["default"][2]
    rows = []
    for name in cands:
        preds = predict_suite(name, evals, names, cands, pred_dir)
        rows.append({"candidate": name, "shrink_lam": 1.0, "shrink_c": 0.0, **score(preds, evals)})
        # Constant reference on the same suite.
    for c in (0.0, 0.1, 0.2, 0.3):
        rows.append({"candidate": f"constant_{c}", "shrink_lam": 0.0, "shrink_c": c,
                     **score({v: np.zeros(len(evals[v][0]["y"])) for v in evals}, evals, 0.0, c)})
    # Shrinkage grid on every candidate.
    for name in cands:
        preds = dict(np.load(pred_dir / f"{name}.npz"))
        for lam, c in itertools.product((0.9, 0.8, 0.7, 0.6), (0.0, 0.1, 0.2)):
            rows.append({"candidate": name, "shrink_lam": lam, "shrink_c": c, **score(preds, evals, lam, c)})
    df = pd.DataFrame(rows)
    table.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(table, index=False)
    base = df[df.shrink_lam == 1.0].sort_values("worst")
    print(base.round(4).to_string(index=False))
    print("\nBest by worst case (any shrinkage):")
    print(df.sort_values("worst").head(8).round(4).to_string(index=False))
    print("\nConstants:")
    print(df[df.candidate.str.startswith("constant")].round(4).to_string(index=False))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["round3"]:
        main(SUITE3, CANDIDATES3, C.ARTIFACTS / "round3", C.REPORTS / "tables" / "round3_suite.csv")
    elif sys.argv[1:] == ["round4"]:
        main(SUITE3, CANDIDATES4, C.ARTIFACTS / "round4", C.REPORTS / "tables" / "round4_suite.csv")
    elif sys.argv[1:] == ["round5"]:
        main(SUITE5, CANDIDATES5, C.ARTIFACTS / "round5", C.REPORTS / "tables" / "round5_suite.csv")
    else:
        main()
