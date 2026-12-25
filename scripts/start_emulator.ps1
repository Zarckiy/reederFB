# Запуск лёгкого портативного Android-эмулятора из tools\
# с автоматической установкой и открытием reederFB-emulator-x86_64.apk.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

# Безопасный вызов adb.exe в Windows PowerShell 5.1:
# adb пишет служебные сообщения (например, "* daemon not running; starting now...") в stderr,
# а при $ErrorActionPreference = "Stop" перенаправление 2>$null / 2>&1 вызывает NativeCommandError.
function Invoke-Adb {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$AdbArgs
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        return (& $script:AdbExe @AdbArgs 2>&1 | ForEach-Object { $_.ToString() })
    } finally {
        $ErrorActionPreference = $prev
    }
}

try {
    $env:JAVA_HOME = Join-Path $ProjectRoot "tools\jdk-21"
    $env:ANDROID_HOME = Join-Path $ProjectRoot "tools\android-sdk"
    $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
    $env:ANDROID_USER_HOME = Join-Path $ProjectRoot "tools\android-home"
    $env:ANDROID_AVD_HOME = Join-Path $ProjectRoot "tools\avd"
    $env:PATH = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\emulator;$env:ANDROID_HOME\platform-tools;$env:PATH"

    $EmuExe = Join-Path $env:ANDROID_HOME "emulator\emulator.exe"
    $script:AdbExe = Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"
    $ApkPath = Join-Path $ProjectRoot "reederFB-emulator-x86_64.apk"
    if (-not (Test-Path $ApkPath)) {
        $ApkPath = Join-Path $ProjectRoot "reederFB.apk"
    }

    if (-not (Test-Path $EmuExe)) {
        throw "Эмулятор не найден в $EmuExe."
    }
    if (-not (Test-Path $script:AdbExe)) {
        throw "Не найден adb.exe в $script:AdbExe."
    }

    # Если эмулятор ещё не запущен — запускаем новый экземпляр.
    $devicesOut = Invoke-Adb @("devices")
    if ($LASTEXITCODE -ne 0) {
        throw "Ошибка запуска adb devices (код $LASTEXITCODE): $($devicesOut -join ' ')"
    }
    $runningDevices = $devicesOut | Select-String "emulator-\d+\s+device"
    if (-not $runningDevices) {
        Write-Host "Запуск лёгкого Android-эмулятора reederFB_emu (WHPX, 2 ГБ RAM)..." -ForegroundColor Cyan
        Start-Process -FilePath $EmuExe -ArgumentList @(
            "-avd", "reederFB_emu",
            "-gpu", "auto",
            "-memory", "2048",
            "-cores", "4",
            "-no-snapshot-save",
            "-no-boot-anim"
        )
    } else {
        Write-Host "Эмулятор уже запущен — используем активное устройство." -ForegroundColor Cyan
    }

    Write-Host "Ожидание загрузки системы Android..." -ForegroundColor Yellow
    $waitOut = Invoke-Adb @("wait-for-device")
    if ($LASTEXITCODE -ne 0) {
        throw "Ошибка ожидания устройства adb wait-for-device (код $LASTEXITCODE): $($waitOut -join ' ')"
    }
    do {
        Start-Sleep -Seconds 2
        $bootOut = Invoke-Adb @("shell", "getprop", "sys.boot_completed")
        $booted = ($bootOut | Select-Object -Last 1)
        if ($booted) { $booted = $booted.Trim() }
    } while ($booted -ne "1")

    if (Test-Path $ApkPath) {
        Write-Host "Установка APK на эмулятор..." -ForegroundColor Cyan
        $installOut = (Invoke-Adb @("install", "-r", $ApkPath) -join "`n")
        Write-Host $installOut.Trim()
        if ($LASTEXITCODE -ne 0) {
            if ($installOut -match "INSTALL_FAILED_UPDATE_INCOMPATIBLE") {
                Write-Host "Подпись старой установки не совпала — удаляю старый пакет и повторяю установку..." -ForegroundColor Yellow
                Invoke-Adb @("uninstall", "ru.reederfb.app") | Out-Null
                $retryOut = (Invoke-Adb @("install", $ApkPath) -join "`n")
                Write-Host $retryOut.Trim()
                if ($LASTEXITCODE -ne 0) {
                    throw "Не удалось установить APK после переустановки (код $LASTEXITCODE): $retryOut"
                }
            } else {
                throw "Не удалось установить APK через adb install (код $LASTEXITCODE)."
            }
        }
        Write-Host "Запуск приложения reederFB..." -ForegroundColor Green
        $startOut = (Invoke-Adb @("shell", "am", "start", "-n", "ru.reederfb.app/.MainActivity") -join "`n")
        if ($startOut) { Write-Host $startOut.Trim() }
        if ($LASTEXITCODE -ne 0) {
            throw "Не удалось запустить приложение через adb am start (код $LASTEXITCODE): $startOut"
        }
    } else {
        Write-Host "Файл APK ещё не собран. Запустите build_android.bat." -ForegroundColor Yellow
    }
    Read-Host "Готово. Нажмите Enter для закрытия окна"
} catch {
    Write-Host "`n[ОШИБКА ЭМУЛЯТОРА] $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ScriptStackTrace) {
        Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray
    }
    exit 1
}