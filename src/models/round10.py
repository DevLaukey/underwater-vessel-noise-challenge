"""Round 10: train with uncounted VTUAD background-class additions.

About half of the matched test bursts come from VTUAD background-class
recordings (clip matcher: 50.5 % on test, 5.4 % on vessel-only constructions).
Those are not passage references, so they never count towards the target.
m10_dist50 / m10_dist100 add such excerpts to the background in 50 % / 100 %
of windows (matcher background fraction 0.25 / 0.44). Selection uses the same
grouped cross-construction worst-case rule as round 8.

Run: python -m src.models.round10 cv
     python -m src.models.round10 final --candidate <name>
"""
from __future__ import annotations

import argparse

from src.models import round8

SETS = {"m10_dist100": 3000, "m10_dist50": 3000, "m3_base": 6000}
CANDIDATES = {
    "m3 (no distractors)": ["m3_base"],
    "dist100": ["m10_dist100"],
    "dist50": ["m10_dist50"],
    "dist100+dist50": ["m10_dist100", "m10_dist50"],
    "dist100+dist50+m3": ["m10_dist100", "m10_dist50", "m3_base"],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "cv", "final"])
    ap.add_argument("--candidate", default="dist100+dist50")
    a = ap.parse_args()
    for s in a.steps:
        if s == "data":
            [round8.load(v, SETS) for v in SETS]
        elif s == "cv":
            round8.cross_validate(SETS, CANDIDATES, "round10")
        else:
            round8.final(a.candidate, SETS, CANDIDATES, "round10")
