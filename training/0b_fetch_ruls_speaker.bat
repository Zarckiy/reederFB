@echo off
title reederFB: Step 0b - Fetch OpenSLR 96 RuLS Speaker
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\fetch_ruls_speaker.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Script exited with code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%
