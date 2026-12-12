# Round 42 pre-declaration (written 2026-12-07, before any round-42 result)

Context: round 41 (CNNs trained with c40_r, round 38's nine single-factor shifts) scored LB 0.8954, up from about
0.88. Round 40 showed the worst held-out sets are compound shifts, and LightGBM over-predicts when uncounted
excerpts are heavy. Round 42 widens the randomization and extends it to LightGBM. Fold-0 A/B, evaluation only.
Nothing comes from test statistics (threads 36407, 36366, 35368).

## New randomized training set c42_r
24 compound settings, each drawn once (seed C.SEED + 42) from these generic ranges, around c25_b: channel tilt SD
U(1, 6) dB/decade, ripple U(0.5, 3) dB, low-cut probability U(0, 0.5); passage energy range lower end U(-20, -5),
upper end U(10, 25) dB; passage present U(0.3, 0.9); p_fine U(0.2, 0.8), p_long U(0.1, 0.4); background
augmentation probability U(0.3, 1), tilt SD U(2, 6), gain SD U(2, 6); uncounted excerpts probability U(0, 0.9),
their energy upper end U(5, 22) dB (lower end upper - 25). 150 windows per block per setting (90k windows).
c40_r is regenerated with per-minute parts (same seed, so the windows are identical; checked) so that LightGBM's
auxiliary targets exist for it.

## Arms (fold 0)
- CNN: **B** = round 40's arm B (c25 + c40_r); **C** = same configs trained on c25 + c40_r + c42_r.
- LightGBM: **L0** = round 38 fold-0 booster set (c25 only); **L1** = same round 27 recipe on c25 + c40_r + c42_r.
- Blend weight on the CNN a in {0.7, 0.8, 0.9, 1.0}.

## Fresh held-out set ho2 (block (0, 0), 4,000 windows each, seed C.SEED + 4242; decides)
| Name | Change from c25_b |
|---|---|
| ho2_dist_loud | uncounted in 90 % at U(0, 22) dB, passages U(-5, 25) dB |
| ho2_chan_faint | tilt SD 5, ripple 2.5, low-cut 0.4, passages U(-20, 10) dB |
| ho2_bg_dist | background augmentation 100 % (tilt SD 6, gain SD 6), uncounted in 70 % at U(-5, 20) dB |
| ho2_a_mixed | c25_a, tilt SD 4, passages U(-15, 25) dB, p_fine 0.3, present 85 % |
| ho2_present_lo_chan | present 40 %, tilt SD 5.5, ripple 2.75, uncounted in 50 % |
| ho2_blocks_dist | p_fine 0.2, p_long 0.4, uncounted in 80 % at U(-10, 18) dB |
Round 40's ho sets, round 38's sh sets and in-distribution c25_a / c25_b are also reported.

## Selection rule (fixed here)
Among the 16 (CNN arm, LightGBM arm, a) candidates, keep those whose in-distribution worst is at most 0.005 above
the reference (B, L0, 0.8, = round 41's recipe). Pick the lowest ho2 worst; candidates within 0.002 of it are
ranked by ho2 mean. If the reference is picked, nothing changes. Otherwise round 43 refits the picked arms on all
blocks and writes the blend with weight a.
