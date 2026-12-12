"""Grouped validation design.

Synthetic examples have two independent sources of dependence:
  * the SA background window (shared site / recorder / time period),
  * the VTUAD passage (shared clip, and shared hull across clips).
The primary design holds out BOTH at once: fold k validates on backgrounds from
held-out SA sites mixed with passages from held-out VTUAD hulls; training uses
only the other sites and hulls. Site folds are fixed by hand, roughly balanced
by window count; all recorders of a site stay in one fold. Known residual
coupling: recorder 6509 was deployed at both Bird Island (fold 3) and St Croix
(fold 1), so instrument response is shared across those folds.
"""
from __future__ import annotations

import hashlib

import numpy as np

N_FOLDS = 5

# site_id -> fold. Window counts (bank): 1:12000, 5:11008, 13:8000, 4:3168,
# 2:2976, 7:3372, 3:456, 6:317, 9:300, 10:244.
SITE_FOLD = {1: 0, 5: 1, 13: 2, 4: 3, 2: 3, 7: 4, 3: 4, 6: 4, 9: 4, 10: 4}


def site_fold(site_ids) -> np.ndarray:
    return np.array([SITE_FOLD[int(s)] for s in site_ids])


def hull_fold(hull_ids, salt="vtuad-hull") -> np.ndarray:
    """Deterministic hash assignment of VTUAD hulls to folds."""
    out = []
    for h in hull_ids:
        d = hashlib.sha256(f"{salt}:{h}".encode()).hexdigest()
        out.append(int(d, 16) % N_FOLDS)
    return np.array(out)


def grouped_masks(bg_fold, clip_fold, k):
    """Train/validation masks for fold k under the strict double holdout."""
    train = (bg_fold != k) & (clip_fold != k)
    val = (bg_fold == k) & (clip_fold == k)
    return train, val


def site_only_masks(bg_fold, clip_fold, k):
    """Station holdout only (passages may be shared): optimistic w.r.t. vessels."""
    return bg_fold != k, bg_fold == k


def random_masks(n, k, seed=0):
    """Diagnostic random K-fold over examples (shares backgrounds and clips)."""
    f = np.random.default_rng(seed).integers(0, N_FOLDS, n)
    return f != k, f == k
