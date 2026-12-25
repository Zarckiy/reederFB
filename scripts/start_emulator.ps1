# Запуск лёгкого портативного Android-эмулятора из E:\VS\reederFB\tools\
# с автоматической установкой и открытием reederFB-emulator-x86_64.apk.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

try {
    $env:JAVA_HOME = Join-Path $ProjectRoot "tools\jdk-21"
    $env:ANDROID_HOME = Join-Path $ProjectRoot "tools\android-sdk"
    $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
    $env:ANDROID_USER_HOME = Join-Path $ProjectRoot "tools\android-home"
    $env:ANDROID_AVD_HOME = Join-Path $ProjectRoot "tools\avd"
    $env:PATH = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\emulator;$env:ANDROID_HOME\platform-tools;$env:PATH"

    $EmuExe = Join-Path $env:ANDROID_HOME "emulator\emulator.exe"
    $AdbExe = Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"
    $ApkPath = Join-Path $ProjectRoot "reederFB-emulator-x86_64.apk"
    if (-not (Test-Path $ApkPath)) {
        $ApkPath = Join-Path $ProjectRoot "reederFB.apk"
    }

    if (-not (Test-Path $EmuExe)) {
        throw "Эмулятор не найден в $EmuExe."
    }

    # Если эмулятор ещё не запущен — запускаем новый экземпляр.
    $runningDevices = (& $AdbExe devices 2>$null | Select-String "emulator-\d+\s+device")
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
    & $AdbExe wait-for-device
    do {
        Start-Sleep -Seconds 2
        $booted = (& $AdbExe shell getprop sys.boot_completed 2>$null)
        if ($booted) { $booted = $booted.Trim() }
    } while ($booted -ne "1")

    if (Test-Path $ApkPath) {
        Write-Host "Установка APK на эмулятор..." -ForegroundColor Cyan
        $installOut = (& $AdbExe install -r $ApkPath 2>&1 | Out-String)
        Write-Host $installOut.Trim()
        if ($LASTEXITCODE -ne 0) {
            if ($installOut -match "INSTALL_FAILED_UPDATE_INCOMPATIBLE") {
                Write-Host "Подпись старой установки не совпала — удаляю старый пакет и повторяю установку..." -ForegroundColor Yellow
                & $AdbExe uninstall "ru.reederfb.app" 2>&1 | Out-Null
                $retryOut = (& $AdbExe install $ApkPath 2>&1 | Out-String)
                Write-Host $retryOut.Trim()
                if ($LASTEXITCODE -ne 0) {
                    throw "Не удалось установить APK после переустановки (код $LASTEXITCODE): $retryOut"
                }
            } else {
                throw "Не удалось установить APK через adb install (код $LASTEXITCODE)."
            }
        }
        Write-Host "Запуск приложения reederFB..." -ForegroundColor Green
        & $AdbExe shell am start -n "ru.reederfb.app/.MainActivity"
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