@echo off
title reederFB: Step 2 - Train ONNX Voice
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\train_voice.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Script exited with code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%