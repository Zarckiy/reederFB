@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_dict_editor.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] start_dict_editor.ps1 failed with exit code %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
