@echo off
rem Detached launcher for round 47 (CNN ensembling A/B, fold 0).
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round47_log.txt
.venv-gpu\Scripts\python -u -m src.analysis.r47_ens >> artifacts\round47_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round47_log.txt
