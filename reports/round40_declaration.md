# Round 40 pre-declaration (written 2026-12-07, before any round-40 result)

Purpose: round 38 showed that the candidates degrade under simulator shift, and round 39 (fixed 0.8 blend, chosen
by shifted worst case) gained about 0.028 on the public score. Round 40 tests whether training the CNNs on
randomized simulator settings (domain randomization) makes them more robust to shift. Fold-0 A/B, evaluation
only. No setting comes from test statistics (threads 36407, 36366, 35368).

## Arms (fold 0: SA site fold != 0 and VTUAD hull fold != 0)
- A (control): round 38's fold-0 CNNs (width-96 excess + width-128, trained on round 27's c25_a + c25_b).
- B: the same two CNN configurations, trained on c25_a + c25_b plus **c40_r**: 400 windows per block from each
  of round 38's nine shifted settings (3,600 per block, 90k windows; new seed).
- Both arms are reported alone (mean of the two CNNs) and as a fixed 0.2 LightGBM / 0.8 CNN blend with round 38's
  fold-0 LightGBM. The blend is the decision quantity.

## Evaluation sets (block (0, 0) only, 4,000 windows each, new seed)
- In-distribution: c25_a, c25_b (round 27 windows of block (0, 0)).
- Round 38 shifted variants: reported, but arm B has trained on their settings, so they do not decide.
- **New held-out compound shifts (decide):**

| Name | Change |
|---|---|
| ho_chan_dist | c25_b, tilt SD 6, ripple 3, low-cut 0.5, uncounted in 80 % at U(-5, 20) dB |
| ho_faint_bg | c25_b, passages U(-20, 10) dB, background augmentation 100 %, tilt SD 6, gain SD 6 |
| ho_loud_blocks | c25_b, passages U(-5, 25) dB, p_fine 0.2, p_long 0.4 |
| ho_dist_lo | c25_b, passage present 30 %, uncounted in 80 % at U(-5, 20) dB |
| ho_mid | c25_b, tilt SD 4.5, ripple 2.25, low-cut 0.35, uncounted in 65 % at U(-10, 17.5) dB |
| ho_a_chan_hi | c25_a, tilt SD 6, ripple 3, low-cut 0.5 |

## Decision rule (fixed here)
Adopt B if its 0.8 blend beats A's on held-out worst AND held-out mean RMSE, and its in-distribution worst is
no more than 0.005 above A's. If adopted, round 41 refits both CNNs on all blocks of c25_a + c25_b + c40_r and
writes a fixed 0.2 / 0.8 blend with round 27's LightGBM (no stacker, no new CV), as in round 39.

Caveat stated in advance: arm B also sees about 30 % more training windows, so a gain mixes randomization with
data volume.
