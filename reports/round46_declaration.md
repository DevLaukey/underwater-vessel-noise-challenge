# Round 46 pre-declaration (written 2026-12-09, before any round-46 result)

Context: round 44 adopted wider randomization (c44_r, arm D). D gained on edge stresses but lost 0.002-0.005 on
in-range random settings, a possible sign that the two CNNs (w96e10x, w128e10) are too small or too briefly
trained for 422k (fold 0) / 660k (final) windows. Round 46 tests CNN capacity and training length on the same data.
Fold-0 A/B, evaluation only. Nothing comes from test statistics or LB scores (threads 36407, 36366, 35368).

## Arms (fold 0, training data identical to round 44 arm D: c25 + c40_r + c42_r + c44_r, folds != 0)
- Reference **D** = round 44's fold-0 D models (w96e10x + w128e10), reused from `artifacts/round44/`.
- **E** (longer training): w96e16x (width 96, excess maps, 16 epochs) + w128e16 (width 128, 16 epochs).
- **F** (wider + longer): w128e16x (width 128, excess maps, 16 epochs) + w160e16 (width 160, 16 epochs).
Each arm averages its two CNNs. LightGBM is round 42's L1 throughout. CNN weight a in {0.8, 0.9, 1.0}.

## Fresh held-out set ho4 (block (0, 0), 4,000 windows each, seed C.SEED + 4646; decides)
12 settings: 6 drawn (seed C.SEED + 464) from c42_r's ranges and 6 drawn (seed C.SEED + 465) from c44_r's
ranges. ho2, ho3 and in-distribution c25_a / c25_b are also reported.

## Selection rule (fixed here)
Keep candidates whose in-distribution worst is at most 0.005 above the reference D|L1|0.9. Pick the lowest ho4
worst; candidates within 0.002 are ranked by ho4 mean. If the pick uses E or F, round 47 refits it on all blocks;
otherwise nothing changes. If width 160 runs out of GPU memory, arm F is dropped and the rule applies to D and E.
