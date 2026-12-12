"""Block-structured constructed set from the minute-grid simulator (round 6).

Same block design as dataset.py: block (a, b) = SA site fold a x VTUAD hull fold b.

Run: python -m src.synth.minute_dataset --variant m_base [--per-block 6000]
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np

from src import config as C
from src.evaluation import splits
from src.synth import dataset, minute_sim


def generate(variant="m_base", per_block=6000, seed=C.SEED, sources=None, blocks=None, cfg=None, with_parts=False):
    cfg = cfg or minute_sim.VARIANTS[variant]
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = sources or dataset.load_sources()
    long_enough = {int(c) for c in vessel if len(clips[c]) >= 30}
    rng = np.random.default_rng([seed, zlib.crc32(variant.encode())])
    out = {k: [] for k in ["X", "y", "present", "snr_db", "clip", "bg", "bg_fold", "clip_fold"] + ["parts"] * with_parts}
    blocks = blocks or [(a, b) for a in range(splits.N_FOLDS) for b in range(splits.N_FOLDS)]
    for a, b in blocks:
        bpool = np.flatnonzero(bg_fold == a)
        if cfg.test_mask:
            bpool = bpool[np.isfinite(bg[bpool][:, :, 0]).all(1)]
        rec = meta["recorder_site"].to_numpy()[bpool]
        _, inv, cnt = np.unique(rec, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]
        bsel = rng.choice(bpool, per_block, replace=True, p=w / w.sum())
        if cfg.p_bursty_bg:
            # Replace a fraction with recorder-balanced draws from bursty backgrounds.
            hb = (C.BAND_CENTRES_HZ >= 1000) & (C.BAND_CENTRES_HZ <= 4000)
            bb = 10 * np.log10(np.nansum(10 ** (bg[bpool][:, :, hb] / 10), 2))
            bursty = bpool[np.nanmax(bb, 1) - np.nanmedian(bb, 1) >= cfg.bursty_contrast_db]
            _, binv, bcnt = np.unique(meta["recorder_site"].to_numpy()[bursty], return_inverse=True, return_counts=True)
            bw = 1.0 / bcnt[binv]
            swap = rng.random(per_block) < cfg.p_bursty_bg
            bsel[swap] = rng.choice(bursty, swap.sum(), replace=True, p=bw / bw.sum())
        cpool = np.array([c for c in vessel[clip_fold[vessel] == b] if int(c) in long_enough])
        clip_p = None
        if cfg.type_balance:
            lab = cmeta["label"].to_numpy()
            n_type = {t: (lab[vessel] == t).sum() for t in set(lab[vessel])}
            cw = np.array([1.0 / np.sqrt(n_type[lab[c]]) for c in cpool])
            clip_p = cw / cw.sum()
        # Uncounted distractors come from the 16 VTUAD background-class recordings
        # (shared by all blocks: they have no hull to hold out).
        dpool = np.flatnonzero(cmeta["kind"].to_numpy() == "background") if cfg.p_distract else None
        parts = [] if with_parts else None
        X, y, pres, snr, used = minute_sim.simulate_n(bg, bsel, clips, cpool, rng, cfg, dpool, clip_p, parts)
        if with_parts:
            out["parts"].append(np.array(parts, np.float32))
        for k, v in zip(["X", "y", "present", "snr_db", "clip", "bg"], [X, y, pres, snr, used, bsel]):
            out[k].append(v)
        out["bg_fold"].append(np.full(per_block, a)); out["clip_fold"].append(np.full(per_block, b))
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="m_base")
    ap.add_argument("--per-block", type=int, default=6000)
    a = ap.parse_args()
    d = generate(a.variant, a.per_block)
    dataset.save(d, dataset.path_for(a.variant, a.per_block))
    print(a.variant, d["X"].shape, "mean share", d["y"].mean().round(4), "present", d["present"].mean().round(3))
