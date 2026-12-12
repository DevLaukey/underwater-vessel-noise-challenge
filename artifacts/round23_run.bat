@echo off
rem Detached launcher for round 23 (resumes from data/interim/x6_part_* checkpoints).
cd /d "%~dp0.."
set V3_CHAN_DEG=3
set R21_FULL=1
set R21_NEXTRA=12000
set R21_JOBS=12
set PYTHONWARNINGS=ignore
echo === restart %DATE% %TIME% (detached) === >> artifacts\round23_log.txt
python -u -m src.models.round23 data full_ab final >> artifacts\round23_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round23_log.txt
