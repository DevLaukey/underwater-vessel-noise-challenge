@echo off
rem Fold models for the research write-up. Waits for round 50 to release the GPU.
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
:wait
findstr /C:"exit code" artifacts\round50_log.txt >nul 2>&1
if errorlevel 1 (
  ping -n 16 127.0.0.1 >nul
  goto wait
)
echo === start %DATE% %TIME% (detached) === >> artifacts\writeup_log.txt
.venv-gpu\Scripts\python -u -m src.writeup.train_folds >> artifacts\writeup_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\writeup_log.txt
