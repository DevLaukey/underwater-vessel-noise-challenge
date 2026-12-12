@echo off
rem Detached launcher for round 25 (compliant rebuild).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round32_log.txt
python -u -m src.models.round32 cv final >> artifacts\round32_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round32_log.txt
