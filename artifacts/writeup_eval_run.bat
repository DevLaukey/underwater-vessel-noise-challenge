@echo off
rem Write-up evaluation and figures. Waits for the station-held-out models.
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
:wait
findstr /C:"exit code" artifacts\writeup_log.txt >nul 2>&1
if errorlevel 1 (
  ping -n 16 127.0.0.1 >nul
  goto wait
)
echo === start %DATE% %TIME% (detached) === >> artifacts\writeup_eval_log.txt
.venv-gpu\Scripts\python -u -m src.writeup.real_eval real inject resources >> artifacts\writeup_eval_log.txt 2>&1
.venv-gpu\Scripts\python -u -m src.writeup.figures >> artifacts\writeup_eval_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\writeup_eval_log.txt
