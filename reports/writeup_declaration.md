# Research write-up: evaluation plan (written 2026-12-12, before any result below was computed)

Model: the w96e10x CNN of the production recipe (width 96, 10 epochs, excess maps, seed C.SEED), trained five times on
c25_a + c25_b + c40_r + c42_r + c44_r + c49_r. Fold k excludes all backgrounds of site fold k AND all VTUAD hulls of hull
fold k (`src/evaluation/splits.py`). Every result on real data uses the fold model that never saw the station.
Fold 0 = round 49 arm J. Weights are stored as float16 and all results use the stored weights.
Known reuse: earlier rounds used these folds to choose architecture and training ranges (fold 0 most of all), so the
numbers are station-held-out but not untouched by model selection.

1. Injection recovery. Per station, 2,000 released real windows (drawn with replacement) with controlled additions from
   the held-out hull fold, c25_b settings, no background augmentation. Seed C.SEED + 5101. Baselines: constant, received
   level and excess over the window floor, each calibrated by isotonic regression on the OTHER site folds. Metrics: RMSE,
   bias, AUC, RMSE by added-to-background ratio. 95 % intervals: bootstrap over recording days within station; the
   across-station interval resamples stations.
2. Unaltered windows. All 41,840 bank windows, held-out index, per-station summaries with day-block bootstrap.
   Spearman correlation with received level within each recorder.
3. Controls on the same unaltered windows: minutes shuffled; spectral change removed (every minute gets the window's mean
   spectrum at that minute's level); equal-energy excerpts of VTUAD vessel and VTUAD "background"-label recordings.
4. Band occlusion: the bands of one octave-group set to their window floor, change of index on injected and unaltered
   windows.
5. Missing minutes: 0, 1, 3, 5, 8 of 15 minutes removed at random from the injected windows.
6. Intervals: 90 % intervals from absolute residuals binned by prediction, calibrated on the other stations, with
   coverage reported per station.
7. Cases chosen by rule, not by eye: for a station, the window nearest the 99th, 50th and 5th percentile of the index,
   and the loudest (99th percentile of level above recorder floor) window with the lowest index.
All outcomes are reported, including failures.

Amendment (2026-12-12, after a code smoke test with 60 windows per recorder and fold-0 weights in every slot, before any
reported result): duty-cycled stations (e.g. Cape Recife, Riy Banks) have no window with all 15 minutes, so the injection
test keeps each window's own missing minutes instead of the simulator's first / last-minute masks. Such stations were
also absent from the training backgrounds, which require complete windows.

Amendment 2 (2026-12-12, after the smoke test, before any reported result): the 16 VTUAD "background" recordings occur in
training, so control 3 with them is not independent. Two sources that were never added in training are included: real
sound of another South African station, and synthetic noise with a wind-like spectrum (-7 dB per decade in band level).
