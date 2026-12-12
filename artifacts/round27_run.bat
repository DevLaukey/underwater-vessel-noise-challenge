@echo off
rem Detached launcher for round 25 (compliant rebuild).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round27_log.txt
python -u -m src.models.round27 data cv final >> artifacts\round27_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round27_log.txt
