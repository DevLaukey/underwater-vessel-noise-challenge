# Round 44 pre-declaration (written 2026-12-07, before any round-44 result)

Context: round 43 (compound randomization c42_r, CNN + LightGBM, CNN weight 0.9) scored LB 0.9146. Rounds 39,
41 and 43 each gained on LB by selecting or training for robustness to simulator shift. Round 44 tests wider
randomization ranges and more randomized windows. Fold-0 A/B, evaluation only. Nothing comes from test
statistics (threads 36407, 36366, 35368).

## New randomized training set c44_r
48 settings drawn once (seed C.SEED + 44), around c25_b, from ranges wider than c42_r: channel tilt SD
U(0.5, 8), ripple U(0.25, 4), low-cut U(0, 0.6); passage energy lower end U(-25, -5), upper end U(8, 30) dB;
present U(0.2, 0.95); p_fine U(0.1, 0.9), p_long U(0.05, 0.5), excerpt length upper end U(2, 10) min, number
of excerpts 1/2/3 with Dirichlet(1, 1, 1) weights; background augmentation U(0.2, 1), tilt SD U(1, 8), gain SD
U(1, 8), ripple U(0.5, 3); uncounted probability U(0, 1), energy upper end U(0, 25) dB (lower end upper - 25).
150 windows per block per setting (180k windows).

## Arms (fold 0)
- Reference **C|L1** = round 42's pick (c25 + c40_r + c42_r).
- **D|L2**: same CNN configs and LightGBM recipe on c25 + c40_r + c42_r + c44_r.
- CNN weight a in {0.8, 0.9, 1.0}; cross pairs (C|L2, D|L1) are also scored.

## Fresh held-out set ho3 (block (0, 0), 4,000 windows each, seed C.SEED + 4444; decides)
12 settings: 8 drawn at random (seed C.SEED + 444) from c42_r's ranges, which both arms cover, and 4 fixed
stress settings at or just past c42_r's edges:
| Name | Change from c25_b |
|---|---|
| ho3_x_chan | tilt SD 7, ripple 3.5, low-cut 0.6 |
| ho3_x_dist | uncounted in 95 % at U(-3, 22) dB |
| ho3_x_short | p_fine 0.9, excerpt length upper end 2.5 min, 3 excerpts in 50 % |
| ho3_x_quiet_bg | background augmentation 100 %, gain SD 8, passages U(-22, 8) dB |

## Selection rule (fixed here)
Keep candidates whose in-distribution worst is at most 0.005 above the reference C|L1|0.9. Pick the lowest ho3
worst; candidates within 0.002 are ranked by ho3 mean. If the pick uses D or L2, round 45 refits it on all
blocks; otherwise nothing changes.
