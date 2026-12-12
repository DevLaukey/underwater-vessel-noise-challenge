@echo off
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% === >> artifacts\round29_ab_log.txt
python -u -m src.analysis.r29_cnn_ab 60000 6 4 >> artifacts\round29_ab_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round29_ab_log.txt
