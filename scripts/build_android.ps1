# Сборка Angular 21 (читалка + редактор словаря) + Capacitor + нативного Android APK.
# Все инструменты (JDK 21, Android SDK, кэш Gradle) находятся строго внутри E:\VS\reederFB\.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

try {
    $env:JAVA_HOME = Join-Path $ProjectRoot "tools\jdk-21"
    $env:ANDROID_HOME = Join-Path $ProjectRoot "tools\android-sdk"
    $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
    $env:ANDROID_USER_HOME = Join-Path $ProjectRoot "tools\android-home"
    $env:GRADLE_USER_HOME = Join-Path $ProjectRoot ".cache\gradle"
    $env:npm_config_cache = Join-Path $ProjectRoot ".cache\npm"
    $env:PATH = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\platform-tools;$env:PATH"

    # Подключаем окружение Node.js через fnm, если скрипт запущен из .bat с флагом -NoProfile.
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        $FnmCmd = Get-Command fnm -ErrorAction SilentlyContinue
        $FnmExe = if ($FnmCmd) { $FnmCmd.Source } else { $null }
        if (-not $FnmExe) {
            $FnmWinGet = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\Schniz.fnm_Microsoft.Winget.Source_8wekyb3d8bbwe\fnm.exe"
            if (Test-Path $FnmWinGet) { $FnmExe = $FnmWinGet }
        }
        if ($FnmExe) {
            & $FnmExe env --shell powershell | Out-String | Invoke-Expression
        }
    }
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        throw "Не найден npm / Node.js в PATH (проверьте установку Node.js или fnm)."
    }

    New-Item -ItemType Directory -Force -Path $env:GRADLE_USER_HOME, $env:ANDROID_USER_HOME | Out-Null

    Write-Host "[0/4] Синхронизация общих словарей Windows -> Android..." -ForegroundColor Cyan
    $SharedStressSrc = Join-Path $ProjectRoot "models\ru_stress_dict.tsv"
    $AndroidStressDst = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\ru_stress_dict.tsv"
    if (Test-Path $SharedStressSrc) {
        Copy-Item -Force $SharedStressSrc $AndroidStressDst
    }
    $SharedHomoSrc = Join-Path $ProjectRoot "models\ru_homographs.json"
    $AndroidHomoDst = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\ru_homographs.json"
    if (Test-Path $SharedHomoSrc) {
        Copy-Item -Force $SharedHomoSrc $AndroidHomoDst
    }
    $SharedSurnSrc = Join-Path $ProjectRoot "models\ru_surnames.tsv"
$AndroidSurnDst = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\ru_surnames.tsv"
if (Test-Path $SharedSurnSrc) {
    Copy-Item -Force $SharedSurnSrc $AndroidSurnDst
}
$SharedDictSrc = Join-Path $ProjectRoot "data\dictionary.json"
    $AndroidDictDst = Join-Path $ProjectRoot "frontend\public\shared-dictionary.json"
    if (Test-Path $SharedDictSrc) {
        Copy-Item -Force $SharedDictSrc $AndroidDictDst
    }

    Write-Host "[1/4] Сборка Angular 21 (читалка reeder-fb)..." -ForegroundColor Cyan
    Set-Location (Join-Path $ProjectRoot "frontend")
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "Сборка Angular reeder-fb завершилась с кодом $LASTEXITCODE." }

    Write-Host "[2/4] Сборка Angular 21 (редактор словаря dict-editor)..." -ForegroundColor Cyan
    npm run build:dict-editor
    if ($LASTEXITCODE -ne 0) { throw "Сборка Angular dict-editor завершилась с кодом $LASTEXITCODE." }

    Write-Host "[3/4] Синхронизация Capacitor Android..." -ForegroundColor Cyan
    npx cap copy android
    if ($LASTEXITCODE -ne 0) { throw "Синхронизация npx cap copy android завершилась с кодом $LASTEXITCODE." }

    Write-Host "[4/4] Сборка Android APK через Gradle..." -ForegroundColor Cyan
    Set-Location (Join-Path $ProjectRoot "frontend\android")
    .\gradlew.bat assembleDebug -PenableApkSplits=true
    if ($LASTEXITCODE -ne 0) { throw "Сборка Gradle assembleDebug завершилась с кодом $LASTEXITCODE." }

    $ApkDir = Join-Path $ProjectRoot "frontend\android\app\build\outputs\apk\debug"
    $ArmSrc = Join-Path $ApkDir "app-arm64-v8a-debug.apk"
    $X86Src = Join-Path $ApkDir "app-x86_64-debug.apk"
    $ArmDst = Join-Path $ProjectRoot "reederFB-arm64.apk"
    $X86Dst = Join-Path $ProjectRoot "reederFB-emulator-x86_64.apk"

    if (Test-Path $ArmSrc) { Copy-Item -Force $ArmSrc $ArmDst }
    if (Test-Path $X86Src) { Copy-Item -Force $X86Src $X86Dst }

    Write-Host "`n[ГОТОВО] Собраны раздельные облегчённые APK:" -ForegroundColor Green
    if (Test-Path $ArmDst) { Write-Host "  * Для смартфона Android (arm64): $ArmDst" -ForegroundColor Green }
    if (Test-Path $X86Dst) { Write-Host "  * Для ПК-эмулятора (x86_64):    $X86Dst" -ForegroundColor Green }
    Read-Host "Нажмите Enter для закрытия окна"
} catch {
    Write-Host "`n[ОШИБКА СБОРКИ] $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ScriptStackTrace) {
        Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray
    }
    exit 1
}
