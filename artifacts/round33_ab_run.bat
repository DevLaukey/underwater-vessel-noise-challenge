@echo off
rem Detached launcher for round 33 CNN capacity A/B.
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% (detached) === >> artifacts\round33_ab_log.txt
python -u -m src.analysis.r33_cnn_capacity >> artifacts\round33_ab_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round33_ab_log.txt
