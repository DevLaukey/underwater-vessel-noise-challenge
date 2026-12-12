"""Round 17: test-matched simulator (one excerpt per window, calibrated channel spread).

Label-free evidence (reports/tables/round17_pairs.json, round17_channel_sweep.json): test
windows hold one excerpt per kind, and fitted event tilts on test spread about half as
widely as with tilt_sd 3 dB/decade (1.75 matches). Variants m17 / m17_alt in minute_sim.

Steps:
  data   generate m17, m17_alt (2000/block) with acoustic, matcher, v3 and event caches,
         and their event-training sets (400/block, ground-truth parts)
  ab     grouped CV of r11+v3+ev, validated on m11, m13, m17, m17_alt, for three
         training mixes: old (m11+m13, as round 16), new (m17+m17_alt), both
  final  --train <sets...>: train on those sets, write submissions/submission_round17.csv
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np

from src import config as C
from src.data import io
from src.models import round12, round14, round16, zoo

NEW = ("m17", "m17_alt")
round16.ETRAIN.update({v: 400 for v in NEW})
EVAL = {"m11": 2000, "m13": 2000, "m17": 2000, "m17_alt": 2000}
MIXES = {"old": ["m11", "m13"], "new": list(NEW), "both": ["m11", "m13", *NEW]}


def data():
    for v in NEW:
        round12.load(v, 2000); print("features ready", v, flush=True)
        round14.v3_cache(v, 2000); print("v3 ready", v, flush=True)
        round16.window_cache(v, 2000); print("window events ready", v, flush=True)
        round16.etrain_cache(v); print("event-training set ready", v, flush=True)


def ab():
    round16.install(EVAL)
    out = {}
    for name, tr in MIXES.items():
        piv = round12.cross_validate(("r11+v3+ev",), EVAL, tr, f"round17_ab_{name}")
        out[name] = piv.round(4).to_dict("index")["r11+v3+ev"]
        print(name, out[name], flush=True)
    (C.REPORTS / "tables" / "round17_ab.json").write_text(json.dumps(out, indent=1))


def final(train, tag="round17"):
    import pandas as pd
    from src.features import acoustic, decompose
    from src.inference import submission
    from src.models import round11
    sets = {v: 2000 for v in train}
    round16.install(sets)
    dat = {v: round12.load(v, 2000) for v in sets}
    mats = {v: round12.assemble(*dat[v][1:], "r11+v3+ev") for v in sets}
    names = mats[train[0]][1]
    X = np.concatenate([mats[v][0] for v in sets])
    y = np.concatenate([dat[v][0]["y"] for v in sets])
    pres = np.concatenate([dat[v][0]["present"] for v in sets])
    reg = zoo.LGBMRegressor("cross_entropy").fit(X, y, None, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(X, pres.astype(float)), 800)
    T = round16._etrain_all()
    em = round16.fit_event_model(T, np.ones(len(T["y"]), bool))
    out_dir = C.ARTIFACTS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    em.save_model(str(out_dir / "event_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"feature_names": names, "train": train,
                                                      "etrain": list(round16.ETRAIN)}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); MFt = round11.test_match_features()
    Dt, dn = decompose.compute(Xt, MFt, round11.MATCH_NAMES)
    et = round16.test_cache()
    EVt = round16.aggregate(et, em.predict(et["F"]))
    Ft, tn = round12.assemble(Fa, an, MFt, ((Dt, round14.v3_test()), EVt), dn, "r11+v3+ev")
    assert tn == names
    share, score = np.clip(reg.b.predict(Ft), 0, 1), np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / f"submission_{tag}.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    prev = pd.read_csv(C.SUBMISSIONS / ("submission_round16.csv" if tag == "round17" else "submission_round17.csv")).set_index("ID").loc[t[C.ID_COL], C.TARGET].to_numpy()
    print("written", out, checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr prev", round(float(np.corrcoef(share, prev)[0, 1]), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "ab", "final"])
    ap.add_argument("--train", nargs="+", default=["m11", "m11_alt", "m13", "m13_alt", *NEW])
    a = ap.parse_args()
    for s in a.steps:
        {"data": data, "ab": ab, "final": lambda: final(a.train)}[s]()
