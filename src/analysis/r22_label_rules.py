"""Round 22b: offline scoring of x4 labeling rules from the stored per-labeling fits.

Reads round22_x4_diag_<variant><suffix>_rows.csv (written with R22_TAG=_res, which stores every
labeling's (cost, share, labels, energies)). Rules, all applied to the same fits (no refitting):
  base       argmin cost (round 21)
  maxv1      argmin over labelings with at most one vessel event (the simulator, like test,
             places at most one vessel excerpt per window)
  pen<l>     maxv1, and any labeling with a vessel pays cost * (1 + l)
  soft<t>    maxv1, expected share under weights exp(-(cost - cmin) / (t * cmin))

Usage: python -m src.analysis.r22_label_rules m19_res m19_clip10_16_res ...
"""
import json
import sys

import numpy as np
import pandas as pd

from src import config as C


def decide(res, rule, par=0.0):
    res = [r for r in res if r[2].count("v") <= 1] if rule not in ("base", "softall") else res
    if not res:
        return 0.0
    cost = np.array([r[0] for r in res]); sv = np.array([r[1] for r in res])
    hasv = np.array(["v" in r[2] for r in res])
    if rule in ("base", "maxv1"):
        return float(sv[np.argmin(cost)])
    if rule == "pen":
        return float(sv[np.argmin(cost * (1 + par * hasv))])
    if rule in ("soft", "softall"):
        w = np.exp(-(cost - cost.min()) / (par * cost.min()))
        return float((w * sv).sum() / w.sum())
    raise ValueError(rule)


RULES = [("base", 0.0), ("maxv1", 0.0)] + [("pen", l) for l in (0.01, 0.02, 0.05, 0.1, 0.2)] + \
        [("soft", t) for t in (0.01, 0.02, 0.05, 0.1)] + [("softall", t) for t in (0.005, 0.01, 0.02, 0.05)]


def score(tag):
    d = pd.read_csv(C.REPORTS / "tables" / f"round22_x4_diag_{tag}_rows.csv")
    res = [json.loads(s) for s in d["res"]]
    y = d["y"].to_numpy()
    out = {"n": len(y)}
    for rule, par in RULES:
        p = np.clip([decide(r, rule, par) for r in res], 0, 1)
        key = rule if rule in ("base", "maxv1") else f"{rule}{par}"
        out[key] = {"rmse": round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
                    "rmse_absent": round(float(np.sqrt(np.mean((p[y == 0]) ** 2))), 4),
                    "rmse_present": round(float(np.sqrt(np.mean((p[y > 0] - y[y > 0]) ** 2))), 4)}
    return out


if __name__ == "__main__":
    rep = {t: score(t) for t in sys.argv[1:]}
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / "round22_label_rules.json").write_text(json.dumps(rep, indent=1))
