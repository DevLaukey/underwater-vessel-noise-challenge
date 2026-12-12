"""Round 19: test-matched channel (m19 / m19_alt) and a polynomial-channel matcher.

Label-free evidence (reports/tables/round19_*.json): the organisers' relative acoustic channel is a
smooth multi-term curve in log f; library fits of test events keep improving up to degree 6, which
our tilt + ripple channel does not reproduce. minute_sim.CHAN19 is calibrated to test's
rms-vs-degree profile. With ground truth on m19, a degree-3/4 matcher raises true-clip recall on
loud windows from 0.61 to 0.82-0.85.

Run once per matcher degree (env V3_CHAN_DEG; caches carry a _d<deg> suffix when deg != 1):
  V3_CHAN_DEG=1 python -m src.models.round19 data ab
  V3_CHAN_DEG=3 python -m src.models.round19 data ab
  final: V3_CHAN_DEG=<best> python -m src.models.round19 final   -> submissions/submission_round19.csv
Both arms use the same event-training sets (m19, m19_alt) and the same grouped folds.
"""
from __future__ import annotations

import argparse
import json

from src import config as C
from src.models import matcher_v3, round12, round14, round16

SETS = {"m19": 2000, "m19_alt": 2000}
round16.ETRAIN.clear()
round16.ETRAIN.update({"m19": 400, "m19_alt": 400})
TAG = f"round19_d{matcher_v3.CHAN_DEG}"


def data():
    for v in SETS:
        round12.load(v, 2000); print("features ready", v, flush=True)
        round14.v3_cache(v, 2000); print("v3 ready", v, matcher_v3.SUFFIX, flush=True)
        round16.window_cache(v, 2000); print("window events ready", v, flush=True)
        round16.etrain_cache(v); print("event-training set ready", v, flush=True)
    round14.v3_test(); round16.test_cache(); print("test caches ready", flush=True)


def ab():
    round16.install(SETS)
    piv = round12.cross_validate(("r11+v3", "r11+v3+ev"), SETS, list(SETS), f"{TAG}_ab")
    out = piv.round(4).to_dict("index")
    print(TAG, out, flush=True)
    (C.REPORTS / "tables" / f"{TAG}_ab.json").write_text(json.dumps(out, indent=1))


def final():
    from src.models import round17          # its import adds m17 sets to ETRAIN; reset to round 19's
    round16.ETRAIN.clear(); round16.ETRAIN.update({"m19": 400, "m19_alt": 400})
    round17.final(list(SETS), "round19")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "ab", "final"])
    a = ap.parse_args()
    for s in a.steps:
        {"data": data, "ab": ab, "final": final}[s]()
