"""Round 11: three event kinds + source-identity (matcher) features.

Constructions (src/synth/minute_sim.py): m11 matches the test's label-free
statistics (window typology, contrast, matcher event mix, event SNR); m11_alt
varies the rates and SNR range for robustness. In both, VTUAD vessel excerpts
are counted, VTUAD background-class excerpts and natural SA bursts are not.

Matcher features (round9_match.reconstruct, permissive tau) describe what the
visible events are made of: how well each fits vessel vs background-class
clips, and how much window energy the vessel-kind and background-kind events
explain. Candidates with and without them are compared under the grouped
regime on both constructions; selection by worst case.

Run: python -m src.models.round11 data cv
     python -m src.models.round11 final --candidate <name>
"""
from __future__ import annotations

import argparse

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.data import io
from src.models import round8
from src.models import round9_match as r9

SETS = {"m11": 2000, "m11_alt": 2000}
TAU = 1.5
ACCEPT = 1.0
MATCH_NAMES = ["mt_n_vessel", "mt_n_bg", "mt_share_vessel", "mt_share_bg", "mt_share_all",
               "mt_min_rms_vessel", "mt_min_rms_bg", "mt_margin_top", "mt_rms_top", "mt_snr_top",
               "mt_span_top", "mt_margin_2nd", "mt_share_vessel_loose", "mt_n_events"]
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = r9.Library()
    return _LIB


def window_features(W):
    lib = _lib()
    _, info = r9.reconstruct(W, lib, TAU, return_info=True)
    M = np.nansum(10 ** (W / 10))
    f = dict.fromkeys(MATCH_NAMES, 0.0)
    f.update(mt_min_rms_vessel=3.0, mt_min_rms_bg=3.0, mt_margin_top=0.0, mt_rms_top=3.0)
    if not info:
        return [f[k] for k in MATCH_NAMES]
    info = sorted(info, key=lambda e: -e["energy"])
    for e in info:
        good = e["rms"] <= ACCEPT
        is_v = e["rms_vessel"] <= e["rms_bg"]
        frac = e["energy"] / M
        if good:
            f["mt_n_vessel" if is_v else "mt_n_bg"] += 1
            f["mt_share_vessel" if is_v else "mt_share_bg"] += frac
        f["mt_share_all"] += frac
        if is_v:
            f["mt_share_vessel_loose"] += frac
        f["mt_min_rms_vessel"] = min(f["mt_min_rms_vessel"], e["rms_vessel"])
        f["mt_min_rms_bg"] = min(f["mt_min_rms_bg"], e["rms_bg"])
    top = info[0]
    f.update(mt_margin_top=top["rms_bg"] - top["rms_vessel"], mt_rms_top=top["rms"], mt_snr_top=top["peak_snr_db"],
             mt_span_top=top["last"] - top["first"] + 1, mt_n_events=len(info),
             mt_margin_2nd=(info[1]["rms_bg"] - info[1]["rms_vessel"]) if len(info) > 1 else 0.0)
    return [f[k] for k in MATCH_NAMES]


def _chunk(X):
    return [window_features(W) for W in X]


def match_features(X, n_jobs=11, chunk=500):
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(X[i:i + chunk]) for i in range(0, len(X), chunk))
    return np.array([r for p in parts for r in p], float)


def match_cache(variant, per):
    path = C.INTERIM / f"match_feat_{variant}_{per}.npy"
    if not path.exists():
        from src.synth import dataset
        d = dataset.load(variant, per)
        np.save(path, match_features(d["X"].astype(float)))
    return np.load(path)


def test_match_features():
    path = C.INTERIM / "match_feat_test.npy"
    if not path.exists():
        np.save(path, match_features(io.table_to_cube(io.load_test())))
    return np.load(path)


def _install_matcher():
    """Make round8.load return acoustic + matcher features for SETS variants."""
    base_load = round8.load

    def load(variant, sets=SETS):
        d, F, names = base_load(variant, sets)
        if variant in SETS:
            F = np.c_[F, match_cache(variant, sets[variant])]
            names = list(names) + MATCH_NAMES
        return d, F, names
    round8.load = load


CANDIDATES = {
    "m11 acoustic": ["m11"],
    "m11 +matcher": ["m11"],
    "m11+alt +matcher": ["m11", "m11_alt"],
}


def cross_validate():
    from src.evaluation import cv
    _install_matcher()
    orig = cv.select
    rows = {}
    for cand in CANDIDATES:
        # Acoustic-only candidates drop the matcher columns.
        cv.select = (lambda names, families=None, exclude=(): [i for i in orig(names, families, exclude)
                                                                if not names[i].startswith("mt_")]) \
            if "acoustic" in cand else (lambda names, families=None, exclude=(): orig(names, families, exclude)
                                        + [i for i, n in enumerate(names) if n.startswith("mt_")])
        rows[cand] = round8.cross_validate(SETS, {cand: CANDIDATES[cand]}, f"round11_{cand.replace(' ', '_').replace('+', 'p')}")
    cv.select = orig
    import pandas as pd
    piv = pd.concat(rows.values())
    print(piv.round(4).sort_values("worst").to_string())
    piv.to_csv(C.REPORTS / "tables" / "round11_cv_summary.csv")


def final(candidate):
    from src.evaluation import cv
    from src.features import acoustic
    _install_matcher()
    orig = cv.select
    use_mt = "acoustic" not in candidate
    cv.select = lambda names, families=None, exclude=(): [i for i in orig(names, families, exclude) if not names[i].startswith("mt_")] \
        + ([i for i, n in enumerate(names) if n.startswith("mt_")] if use_mt else [])
    # round8.final computes test features with acoustic.compute only; extend it with matcher features.
    base_compute = acoustic.compute

    def compute_with_matcher(cube):
        F, names = base_compute(cube)
        if use_mt and len(cube) == 1500:
            return np.c_[F, test_match_features()], list(names) + MATCH_NAMES
        return F, names
    acoustic.compute = compute_with_matcher
    round8.acoustic.compute = compute_with_matcher
    try:
        round8.final(candidate, SETS, CANDIDATES, "round11")
    finally:
        acoustic.compute = base_compute
        round8.acoustic.compute = base_compute
        cv.select = orig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["data", "cv", "final"])
    ap.add_argument("--candidate", default="m11+alt +matcher")
    a = ap.parse_args()
    for s in a.steps:
        if s == "data":
            for v, per in SETS.items():
                round8.load(v, SETS)
                match_cache(v, per)
                print("ready", v, flush=True)
            test_match_features()
            print("ready test", flush=True)
        elif s == "cv":
            cross_validate()
        else:
            final(a.candidate)
