@echo off
rem Detached launcher for round 41 (final refit with domain-randomized CNNs).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round41_log.txt
.venv-gpu\Scripts\python -u -m src.models.round41 >> artifacts\round41_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round41_log.txt
