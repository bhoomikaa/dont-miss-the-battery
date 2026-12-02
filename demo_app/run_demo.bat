@echo off
title Don't Miss the Battery - live demo
cd /d "%~dp0"
echo Starting the live demo (first start takes about 20 seconds)...
set HF_HUB_DISABLE_PROGRESS_BARS=1
set GRADIO_ANALYTICS_ENABLED=False
"%USERPROFILE%\.venvs\dmtb\Scripts\python.exe" app.py
pause
