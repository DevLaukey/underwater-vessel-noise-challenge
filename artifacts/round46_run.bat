@echo off
rem Detached launcher for round 46 (CNN capacity A/B, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round46_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r46_cap >> artifacts\round46_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round46_log.txt
