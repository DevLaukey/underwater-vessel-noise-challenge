@echo off
rem Detached launcher for round 49 (trajectory randomization A/B, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round49_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r49_traj >> artifacts\round49_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round49_log.txt
