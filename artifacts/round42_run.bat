@echo off
rem Detached launcher for round 42 (compound randomization A/B, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round42_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r42_dr2 >> artifacts\round42_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round42_log.txt
