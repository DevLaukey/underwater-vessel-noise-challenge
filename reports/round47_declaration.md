# Round 47 pre-declaration (written 2026-12-09, before any round-47 result)

Context: round 46 found that more epochs or wider CNNs do not beat round 44's arm D (w96e10x + w128e10) on the fresh
ho4 set. The cheaper remaining lever is variance reduction: averaging more CNNs trained on the same data. Fold-0 A/B,
evaluation only. Nothing comes from test statistics or LB scores (threads 36407, 36366, 35368). ho4 has already been
looked at, so a fresh set decides.

## Arms (fold 0, training data identical to round 44 arm D: c25 + c40_r + c42_r + c44_r, folds != 0)
- Reference **D** = round 44's fold-0 D pair (w96e10x + w128e10, seed C.SEED).
- **G** (seed averaging): D's pair plus the same pair retrained with seed C.SEED + 47 (4 CNNs averaged).
- **H** (architecture averaging): D's pair plus round 46's fold-0 F pair (w128e16x + w160e16), 4 CNNs averaged.
LightGBM is round 42's L1 throughout. CNN weight a in {0.8, 0.9, 1.0}.

## Fresh held-out set ho5 (block (0, 0), 4,000 windows each, seed C.SEED + 4747; decides)
12 settings: 6 drawn (seed C.SEED + 474) from c42_r's ranges and 6 drawn (seed C.SEED + 475) from c44_r's ranges,
built exactly as ho4. ho2, ho3, ho4 and in-distribution c25_a / c25_b are also reported.

## Selection rule (fixed here)
Keep candidates whose in-distribution worst is at most 0.005 above the reference D|L1|0.9. Pick the lowest ho5
worst; candidates within 0.002 are ranked by ho5 mean. If the pick uses G or H, round 48 refits the extra pair on
all blocks (round 45's data) and averages it with round 45's pair; otherwise nothing changes.
