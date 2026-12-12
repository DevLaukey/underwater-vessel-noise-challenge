# Code for the research write-up

Author: Victor Mwaura (Zindi username: Laukey). Repository: https://github.com/DevLaukey/underwater-vessel-noise-challenge. This package reproduces the analysis, tables, figures and maps of the write-up.

## Inputs to add
1. Put the challenge folder South_African_Real_Acoustics in the package root. The challenge data are not redistributed here.
2. For the added-passage tests only, download VTUAD v1.3.2 (CC BY 4.0, about 4.6 GB) with the script below.

## Setup
Python 3.11 on Windows 11. A GPU is optional.
```
pip install -r requirements.txt
```

## Run
```
python -m src.data.sa_windows                 # background windows
python -m src.writeup.real_eval real          # unaltered windows, controls, cases
sh data/external/vtuad/download.sh
python -m src.synth.vtuad_prepare
python -m src.synth.vtuad_features
python -m src.writeup.real_eval inject        # added-passage tests
python -m src.writeup.figures                 # figures and maps
```
The saved tables are in reports/tables/writeup. The five station-held-out networks are in artifacts/writeup, stored as 16-bit floats. The evaluation plan and its amendments are in reports/writeup_declaration.md.

## Retraining
python -m src.writeup.train_folds retrains the networks. This step needs the mixture sets, which python -m src.models.round27 data and the script itself generate from fixed seeds. Use a GPU with 8 GB.
