@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_android.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] build_android.ps1 failed with exit code %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
