"""Round 13: background spectral-balance augmentation.

Label-free comparison (round 12) showed test windows differ from m11 mainly in
their backgrounds: flatter floors (slope p90 -1.2 vs -6.3 dB/decade) and less
low-frequency energy (LF fraction 0.58 vs 0.72). m13 / m13_alt are m11 / m11_alt
plus a background tilt augmentation (p 0.6, tilt N(+4, 3.5) dB/decade about
1 kHz), which reproduces the test floor-slope distribution. Training mixes are
compared on all four constructions under the grouped regime; worst case decides.

Run: python -m src.models.round13 data cv
     python -m src.models.round13 final --mix <name>
"""
from __future__ import annotations

import argparse

from src.models import round11, round12

SETS = {"m11": 2000, "m11_alt": 2000, "m13": 2000, "m13_alt": 2000}
MIXES = {"r11 data": ["m11", "m11_alt"], "r13 data": ["m13", "m13_alt"], "all four": list(SETS)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "cv", "final"])
    ap.add_argument("--mix", default="all four")
    a = ap.parse_args()
    for s in a.steps:
        if s == "data":
            for v in ("m13", "m13_alt"):
                round12.load(v, SETS[v]); print("ready", v, flush=True)
        elif s == "cv":
            import pandas as pd
            out = {}
            for mix, tr in MIXES.items():
                piv = round12.cross_validate(("r11",), SETS, tr, f"round13_{mix.replace(' ', '_')}")
                out[mix] = piv.loc["r11"]
            tab = pd.DataFrame(out).T; tab["worst"] = tab[list(SETS)].max(1)
            print(tab.round(4).sort_values("worst").to_string(), flush=True)
            tab.to_csv(round12.C.REPORTS / "tables" / "round13_summary.csv")
        else:
            round12.final("r11", {v: SETS[v] for v in MIXES[a.mix]}, "round13")
