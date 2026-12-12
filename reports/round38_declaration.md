# Round 38 pre-declaration (written 2026-12-05, before any round-38 result)

Purpose: round 37 improved worst-case grouped CV by 0.017 over round 32 but public RMSE only by 0.006. Before
adding data, measure how each candidate (LightGBM, CNN mean, fixed blends, nested stacker) degrades when the
simulator shifts away from the training variants. Evaluation only: no model is selected or changed for
submission from this round, and no setting comes from test statistics (threads 36407, 36366, 35368).

## Protocol
- Models trained on fold 0's training blocks (SA site fold != 0 and VTUAD hull fold != 0) of round 27's
  c25_a + c25_b windows, exactly as in round 37: LightGBM big|w0.5 and the width-96 excess and width-128 CNNs.
- Stacker: round 37's nested stacker, trained on round 37 OOF rows of folds 1-3 only.
- Evaluation windows: block (0, 0) only (held out on both axes), 4,000 per shifted variant, new seed.
- Metrics: RMSE per variant; mean and worst over the shifted variants; in-distribution c25_a / c25_b as a
  reference.

## Shifted variants (perturbations of c25_b; generic, symmetric where possible, not derived from test)
| Name | Change from c25_b |
|---|---|
| sh_chan_hi | channel tilt SD 6 dB/decade, ripple 3 dB, low-cut in 50 % |
| sh_chan_lo | channel tilt SD 1 dB/decade, ripple 0.5 dB, no low-cut |
| sh_faint | added-to-background energy ratio U(-20, 10) dB |
| sh_loud | U(-5, 25) dB |
| sh_blocks | p_fine 0.2 (mostly minute-block trajectories), p_long 0.4 |
| sh_bg | background augmentation in 100 %, tilt SD 6 dB/decade, gain SD 6 dB |
| sh_dist | uncounted excerpts in 80 % of windows, U(-5, 20) dB |
| sh_present_lo | passage present in 30 % |
| sh_a_present_hi | c25_a with passage present in 90 % |

## Use of the result
If the stacker loses to a fixed blend on mean or worst shifted RMSE, later rounds select among candidates by
shifted-variant worst case as well as by in-distribution grouped CV. That rule is fixed here, before results.
