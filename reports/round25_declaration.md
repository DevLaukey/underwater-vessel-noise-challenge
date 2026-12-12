# Round 25 pre-declaration (written 2026-11-30, before any round-25 result)

Rulings followed (Zindi staff, 2026-11-24): thread 36407 (no matching of test windows to released recordings
to identify or reconstruct the background or added passage); thread 36366 (no fitting of individual clips to
recover the hidden passage; selection among complete compliant submissions by public score is allowed;
calibration and blend weights from own validation); thread 35368 (no tuning of generators against test
distributions).

## Method
- Features: fixed acoustic summaries (`src/features/acoustic.py`), identical code for simulated and test windows.
  No clip library, matcher or exact-excerpt features at inference.
- Model: LightGBM (cross-entropy objective) for the share, a LightGBM classifier for the evidence score.
- Validation: grouped by South African site fold AND VTUAD hull fold (`reports/validation_strategy.md`).
- Data: released South African measurements (backgrounds) and declared VTUAD v1.3.2 strict-interval clips.

## Declared simulator variants (`src/models/round25.py`)
| Setting | c25_a | c25_b |
|---|---|---|
| Passage present | 60 % | 60 % |
| Trajectory | 60 % fine-placed excerpts of 0.5-6 min (1-3 per window), else minute-block modes with ramps | same |
| Added-to-background energy ratio | U(-15, 20) dB | same |
| Relative channel | tilt SD 3 dB/decade + 1.5 dB ripple + low-cut in 20 % (round-1 defaults) | same |
| Background augmentation | 50 %, tilt SD 4 dB/decade, gain SD 3 dB | same |
| Missing minutes (input format) | first 50 %, last 10 % | same |
| Uncounted VTUAD "background"-label excerpts | none | 50 % of windows, U(-15, 15) dB |

Not used (derived from test inspection): the round-17/19 channel calibration (CHAN19, tilt SD 1.75), bursty
background oversampling, test-matched SNR ranges and presence rates, and type balancing.

## Candidates
`c25_a` (trained on c25_a), `c25_b` (trained on c25_b), `c25_ab` (both). Each is a complete model and a
separate submission. Final entries are chosen among these by grouped CV and, as allowed, by public score.
No setting is changed after a score is seen.
