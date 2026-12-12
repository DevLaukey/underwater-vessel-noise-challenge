@echo off
rem Detached launcher for round 36 CNN A/B (excess maps, width 96).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round36_ab_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r36_cnn >> artifacts\round36_ab_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round36_ab_log.txt
