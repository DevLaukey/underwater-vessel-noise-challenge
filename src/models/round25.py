"""Round 25: compliant rebuild after the Zindi staff rulings of 2026-11-24 (threads 36407, 36366, 35368).

Rules followed:
  * No test window is matched to VTUAD clips or to the South African archive. No clip, offset, gain or
    channel is fitted to a test window. Features are the fixed acoustic summaries in
    src/features/acoustic.py only (no round9_match / matcher_v3 / exact_v4 features).
  * Simulator settings are not tuned against test statistics. The variants below are declared in
    reports/round25_declaration.md before any result is seen. Each is built from the public
    documentation (starter notebook: "time trajectories, relative acoustic channel and energy were
    varied before combination with measured South African backgrounds") with broad generic ranges.
  * One complete model per declared candidate. Selection among complete candidates may use the public
    score (36366 point 3); no parameter is changed after a score is seen.
  * Test inputs are used only for inference.

Run: python -m src.models.round25 data cv final_all
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from src.models import round8
from src.synth import minute_sim

PER_BLOCK = 2000

# Generic base: round-1 channel defaults (tilt + ripple + low-cut, chosen before any test analysis),
# a mixture of trajectory modes, excerpt lengths over a wide range, 1-3 excerpts, wide energy range,
# generic background augmentation. Input-format handling: missing first / last minute.
C25 = replace(
    minute_sim.BASE,
    p_present=0.6,
    p_fine=0.6, fine_min_min=0.5, fine_max_min=6.0, fine_parts=(0.5, 0.3, 0.2),
    snr_db_range=(-15.0, 20.0),
    tilt_sd_db_per_decade=3.0, ripple_db=1.5, p_lowcut=0.2,
    p_bg_aug=0.5, bg_tilt_mean_db_per_decade=0.0, bg_tilt_sd_db_per_decade=4.0, bg_gain_sd_db=3.0, bg_ripple_db=1.5,
    test_mask=True, p_mask_first=0.5, p_mask_last=0.1,
    p_distract=0.0, p_bursty_bg=0.0, type_balance=False, chan_poly_sd=(),
)
VARIANTS = {
    # A: only counted passage references are added.
    "c25_a": C25,
    # B: as A, plus uncounted excerpts of the VTUAD archive's "background"-label recordings in half the
    # windows (the archive's own registry label; whether these count is open in thread 36732).
    "c25_b": replace(C25, p_distract=0.5, distract_snr_db_range=(-15.0, 15.0)),
}
minute_sim.VARIANTS.update(VARIANTS)

SETS = {v: PER_BLOCK for v in VARIANTS}
CANDIDATES = {"c25_a": ["c25_a"], "c25_b": ["c25_b"], "c25_ab": ["c25_a", "c25_b"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "cv", "final_all"])
    a = ap.parse_args()
    for s in a.steps:
        if s == "data":
            for v in SETS:
                round8.load(v, SETS)
        elif s == "cv":
            round8.cross_validate(SETS, CANDIDATES, tag="round25")
        else:
            for c in CANDIDATES:
                round8.final(c, SETS, CANDIDATES, tag=f"round25_{c}")


if __name__ == "__main__":
    main()
