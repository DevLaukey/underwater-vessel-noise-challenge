@echo off
rem Detached launcher for round 43 (final refit of round 42 pick).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round43_log.txt
.venv-gpu\Scripts\python -u -m src.models.round43 >> artifacts\round43_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round43_log.txt
