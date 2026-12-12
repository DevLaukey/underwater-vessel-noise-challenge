"""Round 6: minute-grid controlled-addition simulator.

The organisers' note says VTUAD audio "was converted into minute-level
frequency-band energy summaries" and that time trajectories were then varied.
Their reference conversion keeps complete minutes only. So the addition is
built on the minute grid: each clip becomes n complete minutes, and the
trajectory is made of whole minutes placed at whole-minute offsets. The older
simulator (simulator.py) works at 2 s resolution with stretching, so its
additions have soft, partial-minute edges. Test windows show one-minute steps
of about 15 dB (reports/round6_minute_grid.md).

Mixing, masking and the target are as in simulator.py: linear energy, mixture
rounded to 0.1 dB, target = added / mixture energy over observed cells.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from src import config as C

N = C.N_MINUTES


@dataclass(frozen=True)
class MinuteConfig:
    p_present: float = 0.8
    # Trajectory mode probabilities: one contiguous block, two blocks, a long
    # span (clip minutes tiled over many minutes). Remainder = one block.
    p_split: float = 0.3
    p_long: float = 0.15
    max_block_min: int = 7          # cap on block length taken from a clip
    long_range: tuple = (6, 15)     # minutes covered by a long span
    p_edge: float = 0.1             # block may be truncated by the window edge
    # Per-minute gain: smooth ramp (dB over the trajectory) + i.i.d. jitter.
    ramp_db_sd: float = 4.0
    jitter_db_sd: float = 1.0
    p_reverse: float = 0.5
    # Fine placement: the clip (whole, or a sub-span when longer than
    # fine_max_min minutes) keeps its 2 s resolution and starts at a random 2 s
    # offset, so its edge minutes are partly filled. Remainder = minute modes.
    p_fine: float = 0.0
    fine_max_min: float = 6.0
    fine_min_min: float = 0.0       # excerpt length ~ U(fine_min_min, fine_max_min) when > 0
    # Number of excerpts in fine mode: P(1), P(2), P(3) (renormalised).
    fine_parts: tuple = (1.0, 0.0, 0.0)
    # Energy: added-to-background ratio (dB) over the minutes that carry the
    # addition, uniform in this range.
    snr_db_range: tuple = (-10.0, 25.0)
    # Relative acoustic channel: tilt (dB/decade about 1 kHz) + smooth ripple.
    tilt_sd_db_per_decade: float = 3.0
    ripple_db: float = 1.5
    p_lowcut: float = 0.2
    # Round 19: smooth random channel = sum of Legendre polynomials P_k (k >= 1) over the
    # band range in log f, coefficient SD chan_poly_sd[k-1] dB. When set, it replaces the
    # tilt / ripple / low-cut channel above (label-free test fits need degree 4-6).
    chan_poly_sd: tuple = ()
    # Input format: test misses minute 1 in 41.6 % and minute 15 in 6.7 % of
    # windows and almost nothing else. With test_mask, backgrounds must be
    # complete (minute_dataset filters the pool) and only these masks apply.
    test_mask: bool = True
    p_mask_first: float = 0.416
    p_mask_last: float = 0.067
    round_db: float = 0.1
    # Background augmentation (training only), as in simulator.py.
    p_bg_aug: float = 0.0
    bg_tilt_sd_db_per_decade: float = 6.0
    bg_tilt_mean_db_per_decade: float = 0.0   # round 13: test floors are flatter than SA floors
    bg_ripple_db: float = 2.0
    bg_gain_sd_db: float = 6.0
    # Round 7 ambient bed: the passage reference is a window-long stretch of
    # the VTUAD recording, so the clip's own quiet sound fills every minute and
    # the vessel excerpt sits on top of it. Bed spectrum = mean of the clip's
    # 2 s segments at or below the bed_q broadband quantile; level relative to
    # the clip = U(bed_offset_db_range) dB (0 = natural); per-minute jitter.
    p_bed: float = 0.0
    bed_q: float = 25.0
    bed_offset_db_range: tuple = (0.0, 0.0)
    bed_jitter_db: float = 0.5
    # Round 10 uncounted additions: excerpts of VTUAD *background-class*
    # recordings, placed like passage excerpts and added to the background.
    # They are not passage references, so they never enter the target.
    p_distract: float = 0.0
    distract_snr_db_range: tuple = (-10.0, 15.0)
    # Round 11 (reports/test_eda.md): test backgrounds carry natural SA bursts far
    # more often than a random bank draw, so this fraction of backgrounds comes
    # from bank windows whose 1-4 kHz contrast is at least bursty_contrast_db.
    # Vessel clips are sampled with weight 1/sqrt(clips of that VTUAD type).
    p_bursty_bg: float = 0.0
    bursty_contrast_db: float = 6.0
    type_balance: bool = False


BASE = MinuteConfig()
# Round 6b: after the first AUC scan (lower SNR ceiling, presence 0.85).
BASE2 = replace(BASE, p_present=0.85, snr_db_range=(-15.0, 15.0))
# Round 6c: 2-minute excerpts at 2 s offsets (burst-profile match), 1-3 per window.
BASE3 = replace(BASE2, p_fine=1.0, fine_max_min=2.0, fine_parts=(0.6, 0.33, 0.07), ramp_db_sd=0.0,
                jitter_db_sd=0.0, snr_db_range=(-10.0, 15.0))
VARIANTS = {
    "m3_base": BASE3,
    # Round 7: ambient bed under the excerpts (src/models/round7_bgpred.py notes).
    "m7_bed50": replace(BASE3, p_bed=0.5, snr_db_range=(-10.0, 20.0)),
    "m7_bed100": replace(BASE3, p_bed=1.0, snr_db_range=(-10.0, 20.0)),
    "m7_bedlow50": replace(BASE3, p_bed=0.5, bed_offset_db_range=(-20.0, -5.0)),
    "m7_bedlow80": replace(BASE3, p_bed=0.8, bed_offset_db_range=(-20.0, 0.0)),
    # Round 10: uncounted VTUAD background-class excerpts in half the windows.
    "m10_dist50": replace(BASE3, p_distract=0.5),
    "m10_dist100": replace(BASE3, p_distract=1.0),
    # Round 11: three event kinds, test-matched SNR, busier backgrounds, type balance.
    "m11": replace(BASE3, p_present=0.5, p_distract=0.7, p_bursty_bg=0.55, type_balance=True,
                   snr_db_range=(-12.0, 10.0), distract_snr_db_range=(-12.0, 10.0)),
    # Round 13: + background spectral-balance augmentation (flatter floors, as in test).
    "m13": replace(BASE3, p_present=0.5, p_distract=0.7, p_bursty_bg=0.55, type_balance=True,
                   snr_db_range=(-12.0, 10.0), distract_snr_db_range=(-12.0, 10.0),
                   p_bg_aug=0.6, bg_tilt_mean_db_per_decade=4.0, bg_tilt_sd_db_per_decade=3.5,
                   bg_gain_sd_db=0.0, bg_ripple_db=1.0),
    "m13_alt": replace(BASE3, p_present=0.7, p_distract=0.6, p_bursty_bg=0.2, type_balance=True,
                       snr_db_range=(-10.0, 15.0), distract_snr_db_range=(-10.0, 15.0),
                       p_bg_aug=0.6, bg_tilt_mean_db_per_decade=4.0, bg_tilt_sd_db_per_decade=3.5,
                       bg_gain_sd_db=0.0, bg_ripple_db=1.0),
    # Robustness partner: different rates and a wider SNR range.
    "m11_alt": replace(BASE3, p_present=0.7, p_distract=0.6, p_bursty_bg=0.2, type_balance=True,
                       snr_db_range=(-10.0, 15.0), distract_snr_db_range=(-10.0, 15.0)),
    # Round 17: test windows hold one excerpt per kind (reports/tables/round17_pairs.json).
    "m17": replace(BASE3, fine_parts=(1.0, 0.0, 0.0), tilt_sd_db_per_decade=1.75, p_present=0.5, p_distract=0.7, p_bursty_bg=0.55,
                   type_balance=True, snr_db_range=(-12.0, 10.0), distract_snr_db_range=(-12.0, 10.0)),
    "m17_alt": replace(BASE3, fine_parts=(1.0, 0.0, 0.0), tilt_sd_db_per_decade=1.75, p_present=0.7, p_distract=0.6, p_bursty_bg=0.2,
                       type_balance=True, snr_db_range=(-10.0, 15.0), distract_snr_db_range=(-10.0, 15.0),
                       p_bg_aug=0.6, bg_tilt_mean_db_per_decade=4.0, bg_tilt_sd_db_per_decade=3.5,
                       bg_gain_sd_db=0.0, bg_ripple_db=1.0),
    "m10_dist50_bed":replace(BASE3, p_distract=0.5, p_bed=0.5, bed_offset_db_range=(-20.0, -5.0)),
    "m2_base": BASE2,
    "m2_bgaug": replace(BASE2, p_bg_aug=0.7),
    "m_base": BASE,
    "m_p50": replace(BASE, p_present=0.5),
    "m_p95": replace(BASE, p_present=0.95),
    "m_single": replace(BASE, p_split=0.0, p_long=0.0),
    "m_nolong": replace(BASE, p_long=0.0),
    "m_lowsnr": replace(BASE, snr_db_range=(-20.0, 15.0)),
    "m_highsnr": replace(BASE, snr_db_range=(0.0, 30.0)),
    "m_nochan": replace(BASE, tilt_sd_db_per_decade=0.0, ripple_db=0.0, p_lowcut=0.0),
    "m_strongchan": replace(BASE, tilt_sd_db_per_decade=7.0, ripple_db=3.0, p_lowcut=0.3),
    "m_noramp": replace(BASE, ramp_db_sd=0.0, jitter_db_sd=0.0),
}
# Round 18: second independent draws of the round-17 sets (the variant name seeds the generator).
VARIANTS["m17b"], VARIANTS["m17_altb"] = VARIANTS["m17"], VARIANTS["m17_alt"]


def clip_minutes(seg_power):
    """2 s segment powers -> complete-minute means (organisers' reference code)."""
    n = len(seg_power) // 30
    return seg_power[:n * 30].reshape(n, 30, -1).mean(1)


def _take(m, k, rng):
    """k consecutive minutes of clip-minute array m (tiled if the clip is shorter)."""
    if len(m) >= k:
        s = int(rng.integers(0, len(m) - k + 1))
        return m[s:s + k]
    reps = int(np.ceil(k / len(m))) + 1
    t = np.concatenate([m] * reps)
    s = int(rng.integers(0, len(m)))
    return t[s:s + k]


def _place(out, block, rng, cfg, occupied=None):
    k = len(block)
    if rng.random() < cfg.p_edge:
        start = int(rng.integers(-k + 1, N))
    else:
        start = int(rng.integers(0, max(N - k, 0) + 1))
    a, b = max(start, 0), min(start + k, N)
    out[a:b] += block[a - start:b - start]


def _fine(seg, rng, cfg):
    total = N * 30
    out = np.zeros((total, seg.shape[1]))
    pp = np.asarray(cfg.fine_parts, float)
    for _ in range(int(rng.choice(len(pp), p=pp / pp.sum())) + 1):
        lmin = cfg.fine_max_min if cfg.fine_min_min <= 0 else rng.uniform(cfg.fine_min_min, cfg.fine_max_min)
        k = max(1, min(len(seg), int(round(lmin * 30))))
        s0 = int(rng.integers(0, len(seg) - k + 1))
        p = seg[s0:s0 + k]
        if rng.random() < cfg.p_edge:
            start = int(rng.integers(-k + 30, total - 30 + 1))
        else:
            start = int(rng.integers(0, total - k + 1))
        a, b = max(start, 0), min(start + k, total)
        out[a:b] += p[a - start:b - start]
    return out.reshape(N, 30, -1).mean(1)


def trajectory(seg, rng, cfg):
    """(15, 25) added linear energy for one clip (2 s segment powers)."""
    if rng.random() < cfg.p_reverse:
        seg = seg[::-1]
    if rng.random() < cfg.p_fine:
        out = _fine(seg, rng, cfg)
    else:
        out = _minute_modes(clip_minutes(seg), rng, cfg)
    if cfg.ramp_db_sd or cfg.jitter_db_sd:
        t = np.linspace(-0.5, 0.5, N)
        g = rng.normal(0, cfg.ramp_db_sd) * t + rng.normal(0, cfg.jitter_db_sd, N)
        out *= 10 ** (g / 10)[:, None]
    if cfg.p_bed and rng.random() < cfg.p_bed:
        out = out + _bed(seg, rng, cfg)
    return out


def _bed(seg, rng, cfg):
    e = seg.sum(1)
    quiet = seg[e <= np.percentile(e, cfg.bed_q)].mean(0)
    g = rng.uniform(*cfg.bed_offset_db_range) + rng.normal(0, cfg.bed_jitter_db, N)
    return quiet[None, :] * 10 ** (g / 10)[:, None]


def _minute_modes(m, rng, cfg):
    out = np.zeros((N, m.shape[1]))
    u = rng.random()
    if u < cfg.p_long:
        k = int(rng.integers(cfg.long_range[0], cfg.long_range[1] + 1))
        _place(out, _take(m, k, rng), rng, cfg)
    elif u < cfg.p_long + cfg.p_split:
        total = int(rng.integers(2, min(len(m), cfg.max_block_min) + 2)) if len(m) >= 2 else 2
        k1 = max(1, int(rng.integers(1, total)))
        for k in (k1, max(total - k1, 1)):
            _place(out, _take(m, k, rng), rng, cfg)
    else:
        k = min(len(m), cfg.max_block_min) if rng.random() < 0.7 else int(rng.integers(1, min(len(m), cfg.max_block_min) + 1))
        _place(out, _take(m, k, rng), rng, cfg)
    return out


def _channel_gain(rng, cfg):
    f = C.BAND_CENTRES_HZ
    x = np.log10(f / 1000.0)
    if cfg.chan_poly_sd:
        u = np.linspace(-1.0, 1.0, len(f))             # band index mapped to [-1, 1] (uniform in log f)
        g = sum(rng.normal(0, s) * np.polynomial.legendre.Legendre.basis(k + 1)(u) for k, s in enumerate(cfg.chan_poly_sd))
        return 10 ** (g / 10)
    g = rng.normal(0, cfg.tilt_sd_db_per_decade) * x
    if cfg.ripple_db > 0:
        for _ in range(3):
            g += cfg.ripple_db / 3 * np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * x + rng.uniform(0, 2 * np.pi))
    if rng.random() < cfg.p_lowcut:
        fc = 10 ** rng.uniform(np.log10(40), np.log10(300))
        g += -10 * np.log10(1 + (fc / f) ** 4)
    return 10 ** (g / 10)


def _distractor(dseg, B, mask, rng, cfg, trace=None):
    """Uncounted background-class excerpt, scaled against the background like a passage."""
    T = trajectory(dseg, rng, replace(cfg, p_bed=0.0))
    if trace is not None:
        trace["Td"] = np.where(mask[:, None], T, 0.0)
    D = T * _channel_gain(rng, cfg)[None, :]
    D = np.where(mask[:, None], D, 0.0)
    act = D.sum(1) > 0
    if not act.any():
        return D
    return D * 10 ** (rng.uniform(*cfg.distract_snr_db_range) / 10) * B[act].sum() / D.sum()


def simulate_one(bg_db, seg, rng, cfg=BASE, dseg=None, parts=None):
    mask = np.isfinite(bg_db).all(1)
    if cfg.test_mask:
        mask[:] = True
    if rng.random() < cfg.p_mask_first:
        mask[0] = False
    if rng.random() < cfg.p_mask_last:
        mask[-1] = False
    if mask.sum() < 1:
        mask[:] = np.isfinite(bg_db).all(1)
    B = np.where(mask[:, None], 10 ** (np.nan_to_num(bg_db) / 10), 0.0)
    if cfg.p_bg_aug and rng.random() < cfg.p_bg_aug:
        x = np.log10(C.BAND_CENTRES_HZ / 1000.0)
        g = rng.normal(cfg.bg_tilt_mean_db_per_decade, cfg.bg_tilt_sd_db_per_decade) * x + rng.normal(0, cfg.bg_gain_sd_db)
        for _ in range(3):
            g += cfg.bg_ripple_db / 3 * np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * x + rng.uniform(0, 2 * np.pi))
        B = B * 10 ** (g / 10)[None, :]
    B0 = B
    if dseg is not None and cfg.p_distract and rng.random() < cfg.p_distract:
        B = B + _distractor(dseg, B, mask, rng, cfg, parts)
    present = rng.random() < cfg.p_present
    V = np.zeros_like(B)
    snr = -np.inf
    if present:
        T = trajectory(seg, rng, cfg)
        if parts is not None:
            parts["Tv"] = np.where(mask[:, None], T, 0.0)
        V = T * _channel_gain(rng, cfg)[None, :]
        V = np.where(mask[:, None], V, 0.0)
        act = V.sum(1) > 0
        if not act.any():
            present, V = False, np.zeros_like(B)
        else:
            snr = rng.uniform(*cfg.snr_db_range)
            V *= 10 ** (snr / 10) * B[act].sum() / V.sum()
    M = B + V
    share = float(V.sum() / M.sum())
    if parts is not None:
        # Round 16 ground truth per minute: background, uncounted distractor, vessel.
        # Round 17: full cell arrays and unscaled excerpt shapes (Tv, Td) for oracle fits.
        parts.update(B=B0.sum(1), D=(B - B0).sum(1), V=V.sum(1), Bc=B0, Dc=B - B0, Vc=V)
    mix = np.full(bg_db.shape, np.nan)
    mix[mask] = 10 * np.log10(M[mask])
    if cfg.round_db:
        mix = np.round(mix / cfg.round_db) * cfg.round_db
    return mix, share, present, snr


def simulate_n(bg_cube, bg_sel, clips, clip_pool, rng, cfg, distract_pool=None, clip_p=None, parts=None):
    n = len(bg_sel)
    X = np.empty((n, N, C.N_BANDS), np.float32)
    y, pres, snr, used = np.empty(n), np.empty(n, bool), np.empty(n), np.empty(n, int)
    for i in range(n):
        c = clip_pool[rng.choice(len(clip_pool), p=clip_p)] if clip_p is not None else clip_pool[rng.integers(len(clip_pool))]
        dseg = clips[distract_pool[rng.integers(len(distract_pool))]] if distract_pool is not None else None
        p = {} if parts is not None else None
        X[i], y[i], pres[i], snr[i] = simulate_one(bg_cube[bg_sel[i]], clips[c], rng, cfg, dseg, p)
        if p is not None:
            parts.append(np.stack([p["B"], p["D"], p["V"]]))
        used[i] = c
    return X, y, pres, snr, used
# Round 19: smooth multi-term channel calibrated label-free to test's library-fit rms vs
# polynomial degree (reports/tables/round19_chan_calib*.json).
CHAN19 = (2.0, 2.0, 1.4) + tuple(1.1 * 0.85 ** k for k in range(3, 12))
VARIANTS["m19"] = replace(VARIANTS["m17"], chan_poly_sd=CHAN19)
VARIANTS["m19_alt"] = replace(VARIANTS["m17_alt"], chan_poly_sd=CHAN19)
