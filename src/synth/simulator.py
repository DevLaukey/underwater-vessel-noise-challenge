"""Controlled-addition simulator: real SA background + adapted VTUAD passage.

Re-implements, as far as the published description allows, the organisers'
construction (starter notebook, "Changes"): VTUAD audio -> minute-level band
energy; absolute digital gain discarded; time trajectory, relative acoustic
channel and energy varied; combined with measured South African backgrounds.

Exact organiser parameters are NOT published. Every choice below is an
assumption, randomised over a broad range, and exposed in SimConfig so that
validation can test robustness to misspecification (see reports/simulator_design.md).

Mixing is done in linear energy (10^(L/10)); the mixture is converted back to dB
and rounded to 0.1 dB like Test.csv. The target is computed exactly as defined:
sum of added energy / sum of mixture energy over observed (non-NaN) minute-band
cells of the window.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from src import config as C

SEG_PER_MIN = 30  # 2 s segments per minute


@dataclass(frozen=True)
class SimConfig:
    p_present: float = 0.5
    # Window-level added-to-background energy ratio (dB) for present windows.
    snr_db_range: tuple = (-20.0, 15.0)
    # Trajectory modes: "placed" = passage occupies part of the window, zero
    # added energy outside it; "envelope" = passage spectra tiled over the
    # window and modulated by a closest-point-of-approach envelope.
    p_envelope_mode: float = 0.5
    stretch_range: tuple = (0.75, 5.0)  # log-uniform time stretch of the passage
    p_reverse: float = 0.5
    cpa_width_min_range: tuple = (1.0, 8.0)
    cpa_depth_db_range: tuple = (3.0, 25.0)
    # Placed mode: probability that a passage shorter than the window is placed
    # wholly inside it (no truncation at the window edges).
    p_inside: float = 0.0
    # Probability that the passage's mean band spectrum is replaced by a
    # HearMyShip vessel spectrum (time trajectory kept; see recolour).
    p_recolour: float = 0.0
    # Relative acoustic channel: tilt (dB/decade about 1 kHz) + smooth ripple.
    tilt_sd_db_per_decade: float = 5.0
    ripple_db: float = 2.0
    p_lowcut: float = 0.3  # occasional low-frequency loss (shallow-water cutoff)
    # Input-format masking (whole minutes), on top of the background's own gaps.
    p_mask_first: float = 0.40
    p_mask_last: float = 0.06
    round_db: float = 0.1
    # Background augmentation (training-time only): random spectral tilt/ripple
    # and gain applied to the real SA background, to stop the model treating
    # absolute spectral shape of unseen recorders as evidence of an addition.
    p_bg_aug: float = 0.0
    bg_tilt_sd_db_per_decade: float = 6.0
    bg_ripple_db: float = 2.0
    bg_gain_sd_db: float = 6.0


DEFAULT = SimConfig()

# Named misspecification variants used for robustness evaluation.
VARIANTS = {
    "default": DEFAULT,
    "placed_only": replace(DEFAULT, p_envelope_mode=0.0),
    "envelope_only": replace(DEFAULT, p_envelope_mode=1.0),
    "strong_channel": replace(DEFAULT, tilt_sd_db_per_decade=10.0, ripple_db=4.0),
    "no_channel": replace(DEFAULT, tilt_sd_db_per_decade=0.0, ripple_db=0.0, p_lowcut=0.0),
    "high_snr": replace(DEFAULT, snr_db_range=(-5.0, 20.0)),
    "low_snr": replace(DEFAULT, snr_db_range=(-30.0, 5.0)),
    "mostly_present": replace(DEFAULT, p_present=0.85),
    "short_passages": replace(DEFAULT, stretch_range=(0.5, 1.5)),
    "bgaug": replace(DEFAULT, p_bg_aug=0.7),
    # Presence-rate sensitivity (evaluation) and alternative training prior.
    "p30": replace(DEFAULT, p_present=0.3),
    "p70": replace(DEFAULT, p_present=0.7),
    "p90": replace(DEFAULT, p_present=0.9),
    "bgaug_p70": replace(DEFAULT, p_bg_aug=0.7, p_present=0.7),
    # Robust training: broader channel randomisation.
    "bgaug_widechan": replace(DEFAULT, p_bg_aug=0.7, tilt_sd_db_per_decade=8.0, ripple_db=3.0),
    # --- Round 2 (after the 0.640 public leaderboard result) ---
    # Evaluation-only stress: backgrounds shifted further than any training
    # augmentation (unseen stations / recorders with different spectra).
    "eval_bgshift": replace(DEFAULT, p_bg_aug=1.0, bg_tilt_sd_db_per_decade=10.0, bg_ripple_db=4.0,
                            bg_gain_sd_db=10.0),
    "eval_bgshift_strongchan": replace(DEFAULT, p_bg_aug=1.0, bg_tilt_sd_db_per_decade=10.0, bg_ripple_db=4.0,
                                       bg_gain_sd_db=10.0, tilt_sd_db_per_decade=10.0, ripple_db=4.0),
    # Training: much stronger background augmentation only.
    "bgaug_strong": replace(DEFAULT, p_bg_aug=0.9, bg_tilt_sd_db_per_decade=9.0, bg_ripple_db=3.0,
                            bg_gain_sd_db=8.0),
    # --- Round 3: whole-clip construction ---
    # Plain reading of the construction note: each VTUAD passage clip is used
    # whole, at about natural speed, inside the window. Presence and energy
    # priors are unchanged (not fitted to the test set). The test-shift
    # diagnostics (reports/test_shift_diagnostics.md) also point this way.
    "eval_whole_clip": replace(DEFAULT, p_envelope_mode=0.0, stretch_range=(0.8, 1.25), p_inside=1.0),
    "whole_clip": replace(DEFAULT, p_envelope_mode=0.0, stretch_range=(0.8, 1.25), p_inside=1.0, p_bg_aug=0.7),
    # Hedge: mostly whole clips, some stretched / enveloped passages.
    "whole_clip_mix": replace(DEFAULT, p_envelope_mode=0.15, stretch_range=(0.75, 2.0), p_inside=0.8,
                              p_bg_aug=0.7),
    # --- Round 5: second vessel source (HearMyShip spectra as colour templates) ---
    # Tests whether the models depend on a VTUAD-specific spectral fingerprint.
    "eval_hms": replace(DEFAULT, p_recolour=1.0),
    "hms_mix": replace(DEFAULT, p_recolour=0.5, p_bg_aug=0.9, bg_tilt_sd_db_per_decade=9.0, bg_ripple_db=3.0,
                       bg_gain_sd_db=8.0),
    # Training: broad prior over every unknown construction parameter.
    "broad": replace(DEFAULT, p_bg_aug=0.9, bg_tilt_sd_db_per_decade=9.0, bg_ripple_db=3.0, bg_gain_sd_db=8.0,
                     snr_db_range=(-30.0, 20.0), stretch_range=(0.5, 6.0), tilt_sd_db_per_decade=7.0,
                     ripple_db=3.0),
}


def _passage_minutes(seg_power, rng, cfg, n_min=C.N_MINUTES):
    """Return (15, 25) added linear energy (arbitrary scale) for one passage."""
    p = seg_power
    if rng.random() < cfg.p_reverse:
        p = p[::-1]
    lo, hi = np.log(cfg.stretch_range[0]), np.log(cfg.stretch_range[1])
    stretch = float(np.exp(rng.uniform(lo, hi)))
    n_seg = max(2, int(round(len(p) * stretch)))
    src = np.linspace(0, len(p) - 1, n_seg)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(p) - 1)
    w = (src - i0)[:, None]
    p = (1 - w) * p[i0] + w * p[i1]  # linear-energy interpolation in time
    total = n_min * SEG_PER_MIN
    out = np.zeros((total, p.shape[1]))
    if rng.random() < cfg.p_envelope_mode:
        # Tile the passage to fill the window, then apply a CPA envelope.
        reps = int(np.ceil(total / len(p))) + 1
        tiled = np.concatenate([p] * reps)
        start = int(rng.integers(0, len(p)))
        out = tiled[start:start + total].copy()
        t = np.arange(total) / SEG_PER_MIN
        t0 = rng.uniform(-2, n_min + 2)
        width = rng.uniform(*cfg.cpa_width_min_range)
        depth = rng.uniform(*cfg.cpa_depth_db_range)
        env_db = -depth * (1 - 1 / (1 + ((t - t0) / width) ** 2))
        out *= 10 ** (env_db / 10)[:, None]
    else:
        if len(p) <= total and rng.random() < cfg.p_inside:
            start = int(rng.integers(0, total - len(p) + 1))
        else:
            # Place the passage so that at least 1 minute overlaps the window.
            start = int(rng.integers(-len(p) + SEG_PER_MIN, total - SEG_PER_MIN + 1))
        a, b = max(start, 0), min(start + len(p), total)
        out[a:b] = p[a - start:b - start]
    return out.reshape(n_min, SEG_PER_MIN, -1).mean(1)


def recolour(seg_power, shape):
    """Give a passage the mean band spectrum `shape` (linear, any scale).

    Each band is scaled by one constant, so the passage's time trajectory and
    band-to-band modulation are kept; only the time-averaged spectrum changes.
    """
    base = seg_power.sum(0)
    return seg_power * (shape / shape.sum() * base.sum() / np.maximum(base, 1e-30))[None, :]


def _channel_gain(rng, cfg):
    f = C.BAND_CENTRES_HZ
    x = np.log10(f / 1000.0)
    g = rng.normal(0, cfg.tilt_sd_db_per_decade) * x
    if cfg.ripple_db > 0:
        for _ in range(3):
            k = rng.uniform(0.5, 3.0)
            g += cfg.ripple_db / 3 * np.sin(2 * np.pi * k * x + rng.uniform(0, 2 * np.pi))
    if rng.random() < cfg.p_lowcut:
        fc = 10 ** rng.uniform(np.log10(40), np.log10(300))
        g += -10 * np.log10(1 + (fc / f) ** 4)
    return 10 ** (g / 10)


def simulate_one(bg_db, seg_power, rng, cfg=DEFAULT):
    """bg_db: (15, 25) dB with NaN minutes; seg_power: (n_seg, 25) VTUAD powers.

    Returns mixture dB (15, 25) rounded, target share, presence flag, info dict.
    """
    mask = np.isfinite(bg_db).all(1)
    if rng.random() < cfg.p_mask_first:
        mask[0] = False
    if rng.random() < cfg.p_mask_last:
        mask[-1] = False
    if mask.sum() < 1:
        mask[:] = np.isfinite(bg_db).all(1)
    B = np.where(mask[:, None], 10 ** (np.nan_to_num(bg_db) / 10), 0.0)
    if cfg.p_bg_aug and rng.random() < cfg.p_bg_aug:
        x = np.log10(C.BAND_CENTRES_HZ / 1000.0)
        g = rng.normal(0, cfg.bg_tilt_sd_db_per_decade) * x + rng.normal(0, cfg.bg_gain_sd_db)
        for _ in range(3):
            g += cfg.bg_ripple_db / 3 * np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * x + rng.uniform(0, 2 * np.pi))
        B = B * 10 ** (g / 10)[None, :]
    present = rng.random() < cfg.p_present
    V = np.zeros_like(B)
    snr_db = -np.inf
    if present:
        V = _passage_minutes(seg_power, rng, cfg) * _channel_gain(rng, cfg)[None, :]
        V = np.where(mask[:, None], V, 0.0)
        if V.sum() <= 0:  # passage fell entirely into masked minutes
            present = False
            V[:] = 0
        else:
            snr_db = rng.uniform(*cfg.snr_db_range)
            V *= 10 ** (snr_db / 10) * B.sum() / V.sum()
    M = B + V
    share = float(V.sum() / M.sum())
    mix_db = np.full(bg_db.shape, np.nan)
    mix_db[mask] = 10 * np.log10(M[mask])
    if cfg.round_db:
        mix_db = np.round(mix_db / cfg.round_db) * cfg.round_db
    return mix_db, share, present, {"snr_db": snr_db}


def simulate(bg_cube, bg_idx, clips, clip_idx, seed, cfg=DEFAULT):
    """Vectorised driver. bg_idx / clip_idx: candidate pools (indices) to sample from."""
    rng = np.random.default_rng(seed)
    return _simulate_n(bg_cube, bg_idx, clips, clip_idx, rng, cfg)


def _simulate_n(bg_cube, bg_idx, clips, clip_idx, rng, cfg, n=None, shapes=None):
    """shapes: (k, 25) linear colour templates for recolouring (required if cfg.p_recolour)."""
    n = len(bg_idx) if n is None else n
    X = np.empty((n, C.N_MINUTES, C.N_BANDS))
    y = np.empty(n)
    pres = np.empty(n, bool)
    snr = np.empty(n)
    used_clip = np.empty(n, int)
    for i in range(n):
        b = bg_idx[i]
        c = clip_idx[rng.integers(len(clip_idx))]
        seg = clips[c]
        if cfg.p_recolour and rng.random() < cfg.p_recolour:
            seg = recolour(seg, shapes[rng.integers(len(shapes))])
        X[i], y[i], pres[i], info = simulate_one(bg_cube[b], seg, rng, cfg)
        snr[i] = info["snr_db"]
        used_clip[i] = c
    return X, y, pres, {"snr_db": snr, "clip": used_clip, "bg": np.asarray(bg_idx[:n])}
