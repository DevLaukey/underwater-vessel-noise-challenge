@echo off
rem Detached launcher for round 38 (shift-robustness evaluation of round 37 candidates, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round38_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r38_shift >> artifacts\round38_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round38_log.txt
