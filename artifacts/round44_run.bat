@echo off
rem Detached launcher for round 44 (wider randomization A/B, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round44_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r44_dr3 >> artifacts\round44_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round44_log.txt
