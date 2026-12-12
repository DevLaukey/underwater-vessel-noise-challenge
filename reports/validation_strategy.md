# Validation strategy

Code: `src/evaluation/splits.py`, `src/evaluation/cv.py`, `src/evaluation/metrics.py`; data: `src/synth/dataset.py`.

## 1. Why validation needs constructed examples
No labelled training data are supplied. The only defensible source of `share_added_vessel` labels is to **construct controlled additions ourselves** the way the organisers describe: real SA background plus adapted VTUAD passage, mixed in linear energy, with the target computed by its definition. Validation uses held-out constructed examples. This measures performance *under our simulator's assumptions*; the misspecification study (§5) measures how that estimate moves when those assumptions change.

Unlabelled SA windows are **never** treated as vessel-absent negatives. In constructed examples without an addition, the target is 0 because nothing was added, whatever natural vessel noise the background holds. That matches the organisers' target definition.

## 2. Dependence structure
Each constructed example depends on (a) an SA background window, which shares site, recorder, period and instrument response with others, and (b) a VTUAD clip, which shares its hull and other clips of the same vessel. Site and recorder effects dominate the acoustic variance (median spectra differ by about 30 dB between deployments).

## 3. Block design and regimes
Examples are generated in 25 blocks (site fold a × hull fold b), 6,000 per block (150,000 total, seed 20261017).

* **Site folds** (all recorders of a site together): F0 = Richards Bay (1); F1 = St Croix (5); F2 = Saldanha Bay (13); F3 = Bird Island (4) + Durban (2); F4 = St Francis (7) + Cape Recife (3) + Riy Banks (6) + Fish Hoek (9) + Sea Point (10).
* **Hull folds:** SHA-256 hash of `hull_id` mod 5 (178 hulls).

| Regime | Train | Validate | Purpose |
|---|---|---|---|
| **Grouped (primary)** | blocks a≠k and b≠k | block (k, k) | New stations **and** new vessels; 5 × 6,000 = 30,000 held-out examples |
| Site-only | a≠k | a=k (all hulls) | Station holdout only |
| Random | random 80 % | random 20 % | Diagnostic baseline only |

Within a block, backgrounds are sampled with weights inversely proportional to recorder size, so no single recorder dominates.

Measured effect of the regime (same model, `M01` / `R01` / `R02`):

| Regime | RMSE |
|---|---|
| Grouped | 0.124 |
| Site-only | 0.121 |
| Random | **0.073** |

Random splitting is optimistic by about 0.05 RMSE because backgrounds and recorders are shared. Vessel identity adds only about 0.003 on top of station holdout. **All model selection uses the grouped regime.**

Known residual coupling: recorder 6509 was deployed at Bird Island (F3) and St Croix (F1). Test backgrounds come from withheld stations or periods [D]. The grouped regime approximates the *station* case; a temporal holdout within a site would approximate the *period* case and is expected to be easier, because recorder response is shared.

## 4. Metrics (all on the same held-out observations)
* Primary: RMSE of `share_added_vessel`, and score = 1 − RMSE.
* Supplementary: MAE, bias (mean prediction − truth), per-fold RMSE, RMSE stratified by true share, per-recorder RMSE and bias.
* Uncertainty of the validation estimate: 95 % cluster bootstrap over VTUAD clips (500 resamples), plus paired clip-bootstrap for model comparisons. Fold-to-fold spread (5 site groups) is reported separately and is the larger source of uncertainty.
* Secondary: ROC AUC of `score_added_vessel` against **constructed presence labels** (addition present / absent). These labels are valid because we control the addition. AUC is never computed against SA data as if it were labelled.

## 5. Misspecification (robustness) evaluation
Fold models are evaluated on held-out blocks generated under alternative simulator settings: trajectory mode, channel strength, SNR range, passage length and presence rate (`src/models/robustness.py`, `reports/tables/robustness_misspecification.csv`). This answers "how wrong could our validation number be if the organisers' construction differs?", and it drove two decisions (presence prior kept at 0.5; wider channel randomisation rejected).

## 6. Leakage controls
* Features are fixed per-window transforms with no learned statistics. Learned parameters come only from training blocks.
* Background augmentation is applied only to *training* examples. Validation always uses unaltered real backgrounds (`cv.run(train_data=...)`).
* Blend weights are fixed a priori (0.5/0.5). A leave-one-fold-out weight search is reported only as a check on the gain.
* The test set is used only for inference and for disclosed descriptive diagnostics. No parameter, prior or threshold was set from it.

## 7. Seeds
Global seed 20261017 (`src/config.py`). Dataset RNGs are seeded with (seed, CRC32(variant)), and evaluation sets with seed + 7. LightGBM runs with `deterministic=True`; the CNN uses a fixed torch seed (CPU).
