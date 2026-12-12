@echo off
rem Detached launcher for round 37 (width-96 excess + width-128 CNNs + stacker).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round37_log.txt
.venv-gpu\Scripts\python -u -m src.models.round37 cv final >> artifacts\round37_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round37_log.txt
