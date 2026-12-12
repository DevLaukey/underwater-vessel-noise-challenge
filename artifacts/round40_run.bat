@echo off
rem Detached launcher for round 40 (domain-randomized CNN A/B, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round40_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r40_dr >> artifacts\round40_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round40_log.txt
