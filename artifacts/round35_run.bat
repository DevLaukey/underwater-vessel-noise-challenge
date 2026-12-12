@echo off
rem Detached launcher for round 35 (width-64 CNN + stacker).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round35_log.txt
python -u -m src.models.round35 cv final >> artifacts\round35_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round35_log.txt
