# Solution documentation: Underwater Vessel Noise Challenge

Author: Victor Mwaura (Zindi username: Laukey)

Code repository: https://github.com/DevLaukey/underwater-vessel-noise-challenge

## 1. What the solution does

The model reads one 15-minute window with 25 frequency bands. The model returns two numbers between 0 and 1:

- share_added_vessel: the share of window energy added by the vessel-passage reference. This number is scored.
- score_added_vessel: the evidence for an addition. This number is diagnostic.

The final prediction is a fixed blend: 0.9 times the mean of the CNNs plus 0.1 times a LightGBM model. No step fits anything to the test windows.

| Submission | CNNs averaged | Public score |
|---|---|---|
| submission_round45.csv | 2 | 0.922 |
| submission_round48.csv | 4 | 0.921 |
| submission_round50.csv | 6 | 0.9211 |

## 2. Data

| Source | Version and licence | Use |
|---|---|---|
| South African Real Acoustics | Challenge data | Background windows |
| VTUAD, doi 10.5281/zenodo.23037895 | v1.3.2, CC BY 4.0 | 509 vessel-folder and 16 background-folder recordings for the mixtures |
| Test.csv | Challenge data | Inference |

No pretrained model, AIS data or paid service is needed to train or run the solution.

Background bank: 41,840 windows from ten stations and 16 station-recorder pairs, at most 4,000 windows per pair. Screening removes short minutes, invalid or constant rows, repeated rows and recorder start-up minutes (src/data/sa_windows.py).

## 3. Training mixtures

Each mixture is built in linear energy:

1. Draw a real South African background window.
2. Cut one to three excerpts from a VTUAD vessel recording and place them in the window.
3. Apply a random channel (spectral tilt, ripple, low cut) and a random added-to-background ratio.
4. In some windows, add an excerpt of a VTUAD background-folder recording. This energy counts in the total but not in the target.
5. Compute the target by its definition: added passage energy divided by total energy over the observed cells.

| Set | Settings | Windows |
|---|---|---|
| c25_a, c25_b | Two fixed variants | 300,000 |
| c40_r | Nine shifted variants | 90,000 |
| c42_r | 24 random settings | 90,000 |
| c44_r | 48 random settings, wider ranges | 180,000 |
| c49_r | 48 random settings, random time trajectories | 180,000 |

The ranges and selection rules were written down before each result, in reports/round25_declaration.md and the later declaration files.

## 4. Models

| Part | Configuration | Training windows |
|---|---|---|
| CNN w96e10x | Width 96, 10 epochs, two extra input maps of energy above the window floor, 859,746 parameters | 660,000 or 840,000 |
| CNN w128e10 | Width 128, 10 epochs | 660,000 or 840,000 |
| LightGBM | Acoustic summaries and excess-shape features, direct and product models blended half and half | 480,000 |
| Presence score | LightGBM classifier | 300,000 |

CNN input: band level relative to the window mean, plus a mask of observed minutes. Missing minutes are flagged and never treated as silence. Loss: binary cross-entropy on the share, with a presence head at weight 0.3. Augmentation: time reversal. Predictions average the window and its time reversal.

## 5. Validation

Five folds hold out station groups and VTUAD vessels together. A fold never sees its stations or its vessels in training. The later rounds choose between candidates by the worst result over new simulated settings, with a limit on the loss under the original settings.

Round 49 fold-0 results (Richards Bay held out), RMSE:

| Set | Round 48 recipe | Round 50 recipe |
|---|---|---|
| New held-out settings, worst | 0.1370 | 0.1361 |
| New held-out settings, mean | 0.1134 | 0.1120 |
| Original settings, worst | 0.1115 | 0.1102 |

## 6. How to run

Hardware used: Windows 11 laptop, Intel i7-10750H, 32 GB RAM, NVIDIA RTX 2070 with 8 GB. Python 3.11. Package versions are in requirements.txt. Training used the CUDA 12.1 build of torch 2.5.1.

```
pip install -r requirements.txt
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
sh data/external/vtuad/download.sh
python -m src.synth.vtuad_prepare
python -m src.synth.vtuad_features
python -m src.data.sa_windows
python -m src.models.round27 data cv final
python -m src.models.round43
python -m src.models.round45
python -m src.models.round48
python -m src.models.round50
```

Each final script skips any network with a saved checkpoint. With the saved weights in place, python -m src.models.round50 only runs inference and writes the submission file. The scripts read the declared picks from reports/tables/round42_dr2_summary.json, round44_dr3_summary.json, round47_ens_summary.json and round49_traj_summary.json. Keep those files. round43, round45, round48 and round50 also compare their output with the previous submission file, so keep the submissions folder.

Training time from the logs:

| Step | Minutes |
|---|---|
| Round 43 LightGBM | 14.6 |
| Round 45 CNNs | 32.3 and 29.5 |
| Round 48 CNNs | 19.3 and 24.9 |
| Round 50 CNNs | 85.1 (GPU shared with other work) and 51.3 |

## 7. Seeds and nondeterminism

The global seed is 20261017. The second CNN pair uses seed 20261064. Mixture sets use fixed seeds derived from the global seed. GPU training is not bit-exact, so retrained networks will differ slightly from the saved weights. Use the saved weights to reproduce the submitted files.

## 8. History a reviewer should know

- Rounds 9 to 23 matched test windows to VTUAD recordings. Zindi staff ruled this out on 24 November 2026 (threads 36407 and 36366). Those submissions are not selected, and the final models use none of their features or settings. Their code stays in the repository for the record.
- The idea of uncounted background sound first came from those early matching runs. The final training ranges for this sound are generic and were declared before use. The challenge data page also states that "other acoustic activity can also be present".
- The chance of a missing first or last minute in the mixtures follows the format of the test file, with rounded values of 50 % and 10 %.
- Public scores were used to choose between complete submissions, which staff allow in thread 36366. Blend weights come from own validation.

## 9. Use of AI assistance

Claude Code, an AI coding assistant by Anthropic, helped write code, run experiments and draft documentation. The assistant is not needed to train or run the solution.
