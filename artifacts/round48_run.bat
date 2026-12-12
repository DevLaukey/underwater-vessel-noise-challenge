@echo off
rem Detached launcher for round 48 (final refit of round 47 pick).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round48_log.txt
.venv-gpu\Scripts\python -u -m src.models.round48 >> artifacts\round48_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round48_log.txt
