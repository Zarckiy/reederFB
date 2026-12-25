@echo off
title reederFB: Step 3 - Export ONNX Voice
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\export_onnx.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Script exited with code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%