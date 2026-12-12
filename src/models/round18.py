"""Round 18: more test-matched training data (second independent draws m17b, m17_altb).

Round 15 found half the data costs about 0.003 RMSE, so more data may help modestly.
  data   build caches for m17b, m17_altb (2000/block; no new event-training sets)
  ab     grouped CV of r11+v3+ev validated on m11, m13, m17, m17_alt:
         'both' (round 17) vs 'both+b' (adds m17b, m17_altb to training)
  final  train on m11, m11_alt, m13, m13_alt, m17, m17_alt, m17b, m17_altb
         -> submissions/submission_round18.csv
"""
import argparse
import json

from src import config as C
from src.models import round12, round14, round16, round17

NEW = ("m17b", "m17_altb")
SETS = {**round17.EVAL, **{v: 2000 for v in NEW}}
MIXES = {"both": ["m11", "m13", "m17", "m17_alt"], "both+b": ["m11", "m13", "m17", "m17_alt", *NEW]}
FINAL = ["m11", "m11_alt", "m13", "m13_alt", "m17", "m17_alt", *NEW]


def data():
    for v in NEW:
        round12.load(v, 2000); print("features ready", v, flush=True)
        round14.v3_cache(v, 2000); print("v3 ready", v, flush=True)
        round16.window_cache(v, 2000); print("window events ready", v, flush=True)


def ab():
    round16.install(SETS)
    out = {}
    for name, tr in MIXES.items():
        piv = round12.cross_validate(("r11+v3+ev",), SETS, tr, f"round18_ab_{name}")
        out[name] = piv.round(4).to_dict("index")["r11+v3+ev"]
        print(name, out[name], flush=True)
    (C.REPORTS / "tables" / "round18_ab.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "ab", "final"])
    a = ap.parse_args()
    for s in a.steps:
        {"data": data, "ab": ab, "final": lambda: round17.final(FINAL, "round18")}[s]()
