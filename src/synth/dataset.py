"""Generate the block-structured synthetic training/validation set.

Block (a, b) contains examples whose background comes from SA site fold a and
whose passage comes from VTUAD hull fold b. Any CV fold k can then train on
blocks with a != k and b != k and validate on block (k, k).

Run: python -m src.synth.dataset [--variant default] [--per-block 6000]
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np

from src import config as C
from src.data import sa_windows
from src.evaluation import splits
from src.synth import simulator
from src.synth.vtuad_features import load_segments


def load_sources():
    bg, meta = sa_windows.load_bank()
    clips, cmeta = load_segments()
    vessel = np.flatnonzero(cmeta["kind"].to_numpy() == "vessel")
    bg_fold = splits.site_fold(meta["site_id"])
    clip_fold = np.full(len(cmeta), -1)
    clip_fold[vessel] = splits.hull_fold(cmeta["hull_id"].iloc[vessel])
    return bg, meta, bg_fold, clips, cmeta, clip_fold, vessel


def generate(variant="default", per_block=6000, seed=C.SEED, sources=None, blocks=None):
    cfg = simulator.VARIANTS[variant]
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = sources or load_sources()
    rng = np.random.default_rng([seed, zlib.crc32(variant.encode())])
    if cfg.p_recolour:
        # HearMyShip vessels get their own hash folds, held out with the VTUAD hull fold.
        from src.synth import hms_prepare
        shapes, hmeta = hms_prepare.load_spectra()
        hms_fold = splits.hull_fold(hmeta["id"], salt="hms-vessel")
    out = {k: [] for k in ["X", "y", "present", "snr_db", "clip", "bg", "bg_fold", "clip_fold"]}
    blocks = blocks or [(a, b) for a in range(splits.N_FOLDS) for b in range(splits.N_FOLDS)]
    for a, b in blocks:
        bpool = np.flatnonzero(bg_fold == a)
        # Balance recorders inside the block so one recorder cannot dominate.
        rec = meta["recorder_site"].to_numpy()[bpool]
        _, inv, cnt = np.unique(rec, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]
        bsel = rng.choice(bpool, per_block, replace=True, p=w / w.sum())
        cpool = vessel[clip_fold[vessel] == b]
        hshapes = shapes[hms_fold == b] if cfg.p_recolour else None
        X, y, pres, info = simulator._simulate_n(bg, bsel, clips, cpool, rng, cfg, n=per_block, shapes=hshapes)
        out["X"].append(X.astype(np.float32)); out["y"].append(y); out["present"].append(pres)
        out["snr_db"].append(info["snr_db"]); out["clip"].append(info["clip"]); out["bg"].append(info["bg"])
        out["bg_fold"].append(np.full(per_block, a)); out["clip_fold"].append(np.full(per_block, b))
    return {k: np.concatenate(v) for k, v in out.items()}


def path_for(variant, per_block):
    return C.INTERIM / f"synth_{variant}_{per_block}.npz"


def save(data, path):
    np.savez_compressed(path, **data)


def load(variant="default", per_block=6000):
    z = np.load(path_for(variant, per_block))
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="default")
    ap.add_argument("--per-block", type=int, default=6000)
    a = ap.parse_args()
    d = generate(a.variant, a.per_block)
    save(d, path_for(a.variant, a.per_block))
    y = d["y"]
    print(a.variant, d["X"].shape, "mean share", y.mean().round(4), "present", d["present"].mean().round(3),
          "quantiles", np.quantile(y, [.1, .25, .5, .75, .9]).round(3))
