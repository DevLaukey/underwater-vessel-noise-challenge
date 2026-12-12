# Round 49 pre-declaration (written 2026-12-11, before any round-49 result)

Context: wider randomization of channel, energy, background and uncounted excerpts (rounds 40-44) gave four LB gains
in a row; capacity (round 46) did not help and seed averaging (round 48) was flat on LB. The time-trajectory settings
(p_split, max_block_min, long_range, p_edge, ramp_db_sd, jitter_db_sd, fine_min_min) have stayed at round 25's fixed
values in every randomized set. The starter notebook names "time trajectories" as one of the varied factors, so
round 49 randomizes them too. Ranges are generic and chosen here; nothing comes from test statistics or LB scores
(threads 36407, 36366, 35368). Fold-0 A/B, evaluation only.

## New randomized set c49_r (48 settings, 150 windows per block each, seed C.SEED + 49)
c44_r's ranges for every field c44_r draws, plus: p_split U(0, 0.6); max_block_min integer U{3..12};
long_range (integer U{4..9}, 15); p_edge U(0, 0.4); ramp_db_sd U(0, 10); jitter_db_sd U(0, 3);
fine_min_min U(0.25, 1.5).

## Arms (fold 0; training data of round 44 arm D = c25 + c40_r + c42_r + c44_r, folds != 0)
- **D**: round 44's fold-0 pair (w96e10x + w128e10, seed C.SEED).
- **G** (reference, = production round 48): D + round 47's seed C.SEED + 47 pair (4 CNNs).
- **J**: the same pair (seed C.SEED) trained on D's data + c49_r.
- **DJ**: D + J (4 CNNs; same ensemble size as G).
- **GJ**: G + J (6 CNNs).
LightGBM is round 42's L1 throughout. CNN weight a in {0.8, 0.9, 1.0}.

## Fresh held-out set ho6 (block (0, 0), 4,000 windows each, window seed C.SEED + 4949; decides)
12 settings: 4 from c42_r's ranges (seed C.SEED + 494), 4 from c44_r's ranges (seed C.SEED + 495), 4 from c49_r's
ranges (seed C.SEED + 496). ho2-ho5 and in-distribution c25_a / c25_b are also reported.

## Selection rule (fixed here)
Keep candidates whose in-distribution worst is at most 0.005 above the reference G|L1|0.9. Pick the lowest ho6
worst; candidates within 0.002 are ranked by ho6 mean. If the pick uses J (J, DJ or GJ), round 50 refits the J pair
on all blocks (round 45's data + c49_r) and writes the matching final ensemble: J alone, round 45's pair + J, or
round 48's four + J. If the pick is D or G, nothing changes and round 48 remains the production recipe.
