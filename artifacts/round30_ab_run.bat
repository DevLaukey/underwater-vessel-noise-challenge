@echo off
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% === >> artifacts\round30_ab_log.txt
python -u -m src.analysis.r30_x2_ab 4 >> artifacts\round30_ab_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round30_ab_log.txt
