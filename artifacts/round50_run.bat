@echo off
rem Detached launcher for round 50 (final refit of round 47 pick).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round50_log.txt
.venv-gpu\Scripts\python -u -m src.models.round50 >> artifacts\round50_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round50_log.txt
