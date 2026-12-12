@echo off
rem Detached launcher for round 25 (compliant rebuild).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round25_log.txt
python -u -m src.models.round25 data cv final_all >> artifacts\round25_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round25_log.txt
