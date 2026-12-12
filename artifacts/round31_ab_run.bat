@echo off
cd /d "%~dp0.."
set PYTHONWARNINGS=ignore
echo === start %DATE% %TIME% === >> artifacts\round31_ab_log.txt
python -u -m src.analysis.r31_cnn_variants 10 >> artifacts\round31_ab_log.txt 2>&1
echo === exit code %ERRORLEVEL% %DATE% %TIME% === >> artifacts\round31_ab_log.txt
