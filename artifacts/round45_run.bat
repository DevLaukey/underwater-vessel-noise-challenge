@echo off
rem Detached launcher for round 45 (final refit of round 44 pick).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round45_log.txt
.venv-gpu\Scripts\python -u -m src.models.round45 >> artifacts\round45_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round45_log.txt
