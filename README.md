# Underwater Vessel Noise Challenge: reproducible solution

> **Current solution (December 2026):** see `writeup/solution_documentation.md` for the final models (rounds 45, 48 and 50), run steps and history, and `writeup/Laukey_writeup.pdf` for the real-data study. The text below describes the first October version and is kept for the record.

Estimate `share_added_vessel`, the fraction of window energy contributed by a controlled vessel-passage addition, for 1,500 fifteen-minute, 25-band test windows. Scored by 1 − RMSE. `score_added_vessel` is a diagnostic presence-evidence score.

**Approach in one paragraph.** No labelled training data are supplied. The organisers state that the additions come from public VTUAD v1.3.2 passage recordings (ONC, CC BY 4.0) mixed with measured South African backgrounds. We therefore rebuild that process: 41,841 screened real SA background windows plus VTUAD passages converted with the organisers' reference band-power code, with randomised time trajectory, channel and energy. Mixing is done in linear energy, and the target is computed by its definition. Models are validated with a strict **station × vessel holdout**. The final model is an equal-weight average of a LightGBM (cross-entropy) model on physically motivated features and a small CNN on the raw time-frequency window. Both are trained with background augmentation for robustness to unseen recorders.

Key reports: `reports/research_writeup.md` (full write-up), `reports/final_status.md`, `reports/experiments.csv`.

## Layout
```
src/config.py            paths, band grid, seed
src/data/                io (schema, dB<->energy, cube<->table), sa_windows (background bank)
src/synth/               vtuad_prepare, vtuad_features, simulator, dataset
src/features/acoustic.py per-window feature families
src/models/              zoo (baselines/LGBM), cnn, experiments, robustness, train_final
src/evaluation/          splits, cv, metrics, registry
src/inference/           predict (Test -> submission), submission (independent validator)
src/analysis/            inventory, sa_audit, vtuad_eda, real_data
tests/                   pytest suite
reports/ figures/ artifacts/ submissions/ data/interim/ data/external/
```

## Setup
Python 3.11 (tested on 3.11.3, Windows 11, Intel i7-10750H 6C/12T, 32 GB RAM, CPU only).
```
pip install -r requirements.txt
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```
Place the challenge files in the project root as supplied: `Test (1).csv`, `sample_submission.csv`, `South_African_Real_Acoustics/`.

## Reproduce everything (from raw inputs)
```
sh data/external/vtuad/download.sh          # ~4.6 GB from Zenodo 23037895 (verify: see reports/external_data.md)
python -m src.synth.vtuad_prepare           # verify checksums, reassemble, extract, map clips -> registry
python -m src.synth.vtuad_features          # WAV -> 2 s band powers (checks every clip's SHA-256), ~3 min
python -m src.data.sa_windows               # SA background bank, ~20 s
python -m src.synth.dataset --variant default      # 150k constructed examples (validation)
python -m src.synth.dataset --variant bgaug        # 150k constructed examples (training)
python -m src.models.experiments baselines models regimes bgaug cnn ablations   # CV experiments -> reports/experiments.csv
python -m src.models.robustness bgaug       # misspecification study
python -m src.models.train_final baseline cnn
python -m src.inference.predict --config ensemble --out submissions/submission.csv
python -m src.analysis.real_data            # real-data analysis, maps
python -m pytest -q tests
```

## Reproduce only the submission (from saved artifacts)
```
python -m src.inference.predict --config ensemble --out submissions/submission_repro.csv
python -m src.inference.check_repro submissions/submission.csv submissions/submission_repro.csv
```
Artifacts: `artifacts/baseline/{share_lgb.txt,presence_lgb.txt,config.json}`, `artifacts/cnn/{cnn.pt,config.json}`, `artifacts/ensemble/config.json`.

## Compliance
The test set is inference-only: fixed per-window transforms and saved models, with no fitting, pseudo-labelling or calibration on it. External data are public with documented licences (`reports/external_data.md`). **The team must post the VTUAD source on the Zindi discussion board, as the rules require.** No submission has been uploaded to Zindi by this pipeline.
