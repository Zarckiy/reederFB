@echo off
chcp 65001 >nul
set "PS_TARGET=%~dp0scripts\build_android_release.ps1"
powershell.exe -NoProfile -Command "$p=$env:PS_TARGET; if(Test-Path -LiteralPath $p){$b=[IO.File]::ReadAllBytes($p); if($b.Length -lt 3 -or $b[0] -ne 0xEF -or $b[1] -ne 0xBB -or $b[2] -ne 0xBF){$w=New-Object byte[] ($b.Length+3); $w[0]=0xEF;$w[1]=0xBB;$w[2]=0xBF; [Array]::Copy($b,0,$w,3,$b.Length); [IO.File]::WriteAllBytes($p,$w)}}"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS_TARGET%" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] build_android_release.ps1 failed with exit code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
