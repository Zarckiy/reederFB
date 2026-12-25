# Запуск лёгкого портативного Android-эмулятора из tools\
# с гарантированной установкой актуального reederFB-emulator-x86_64.apk и проверкой версии.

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

# Находит последнюю установленную версию aapt2.exe для чтения versionCode/versionName из APK.
function Find-Aapt2 {
    param([string]$SdkRoot)
    $btDir = Join-Path $SdkRoot "build-tools"
    if (-not (Test-Path $btDir)) { return $null }
    $cand = Get-ChildItem -Path $btDir -Directory |
        Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName "aapt2.exe" } |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
    return $cand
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

    # Ищем уже запущенный эмулятор (emulator-XXXX) в статусе device.
    $devicesOut = Invoke-Adb @("devices")
    if ($LASTEXITCODE -ne 0) {
        throw "Ошибка запуска adb devices (код $LASTEXITCODE): $($devicesOut -join ' ')"
    }
    $emuSerial = ($devicesOut |
        Select-String "^(emulator-\d+)\s+device$" |
        ForEach-Object { $_.Matches[0].Groups[1].Value } |
        Select-Object -First 1)

    if (-not $emuSerial) {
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
        Write-Host "Эмулятор уже запущен ($emuSerial) — используем активное устройство." -ForegroundColor Cyan
    }

    # Дожидаемся появления конкретного serial emulator-\d+ в статусе device (до 90 с).
    Write-Host "Ожидание подключения эмулятора в adb..." -ForegroundColor Yellow
    $deadline = (Get-Date).AddSeconds(90)
    while (-not $emuSerial -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        $devicesOut = Invoke-Adb @("devices")
        $emuSerial = ($devicesOut |
            Select-String "^(emulator-\d+)\s+device$" |
            ForEach-Object { $_.Matches[0].Groups[1].Value } |
            Select-Object -First 1)
    }
    if (-not $emuSerial) {
        throw "Эмулятор не перешёл в статус 'device' за 90 секунд. Последний вывод adb devices: $($devicesOut -join ' | ')"
    }

    # Дожидаемся полной загрузки Android (sys.boot_completed == 1).
    Write-Host "Ожидание загрузки системы Android ($emuSerial)..." -ForegroundColor Yellow
    $bootDeadline = (Get-Date).AddSeconds(120)
    $booted = ""
    while ($booted -ne "1" -and (Get-Date) -lt $bootDeadline) {
        Start-Sleep -Seconds 2
        $bootOut = Invoke-Adb @("-s", $emuSerial, "shell", "getprop", "sys.boot_completed")
        $booted = ($bootOut | Select-Object -Last 1)
        if ($booted) { $booted = $booted.Trim() }
    }
    if ($booted -ne "1") {
        throw "Система Android ($emuSerial) не завершила загрузку за 120 секунд."
    }

    # После sys.boot_completed служба PackageManager может ещё инициализироваться — ждём её готовности.
    Write-Host "Проверка готовности PackageManager..." -ForegroundColor Yellow
    $pmDeadline = (Get-Date).AddSeconds(60)
    $pmReady = $false
    while (-not $pmReady -and (Get-Date) -lt $pmDeadline) {
        $pmOut = Invoke-Adb @("-s", $emuSerial, "shell", "pm", "path", "android")
        if ($LASTEXITCODE -eq 0 -and ($pmOut -join "`n") -match "package:") {
            $pmReady = $true
        } else {
            Start-Sleep -Seconds 2
        }
    }
    if (-not $pmReady) {
        throw "PackageManager на $emuSerial не стал готов за 60 секунд."
    }

    if (Test-Path $ApkPath) {
        $apkInfo = Get-Item -LiteralPath $ApkPath
        $apkMb = [math]::Round($apkInfo.Length / 1MB, 2)
        $expectedCode = $null
        $expectedName = $null

        $aapt2 = Find-Aapt2 -SdkRoot $env:ANDROID_HOME
        if ($aapt2) {
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $badging = (& $aapt2 dump badging $ApkPath 2>&1 | Out-String)
            } finally {
                $ErrorActionPreference = $prevEap
            }
            if ($badging -match "versionCode='(\d+)'") { $expectedCode = $Matches[1] }
            if ($badging -match "versionName='([^']+)'") { $expectedName = $Matches[1] }
        }

        Write-Host ("APK для установки: {0} ({1} МБ, изменён {2:yyyy-MM-dd HH:mm:ss})" -f $ApkPath, $apkMb, $apkInfo.LastWriteTime) -ForegroundColor Cyan
        if ($expectedCode -or $expectedName) {
            Write-Host ("Ожидаемая версия из APK: versionName={0}, versionCode={1}" -f $expectedName, $expectedCode) -ForegroundColor Cyan
        }

        # Принудительно останавливаем старый процесс, чтобы не мешал обновлению и кэшу WebView.
        Write-Host "Остановка старого процесса ru.reederfb.app..." -ForegroundColor Cyan
        Invoke-Adb @("-s", $emuSerial, "shell", "am", "force-stop", "ru.reederfb.app") | Out-Null

        Write-Host "Установка APK на эмулятор ($emuSerial)..." -ForegroundColor Cyan
        $installOut = ((Invoke-Adb @("-s", $emuSerial, "install", "-r", "-d", "-t", $ApkPath)) -join "`n").Trim()
        Write-Host $installOut
        $installedOk = ($LASTEXITCODE -eq 0 -and $installOut -match "\bSuccess\b")

        if (-not $installedOk) {
            Write-Host "Обновление поверх не удалось — удаляю старый пакет и выполняю чистую установку..." -ForegroundColor Yellow
            Invoke-Adb @("-s", $emuSerial, "uninstall", "ru.reederfb.app") | Out-Null
            $retryOut = ((Invoke-Adb @("-s", $emuSerial, "install", "-t", $ApkPath)) -join "`n").Trim()
            Write-Host $retryOut
            if ($LASTEXITCODE -ne 0 -or $retryOut -notmatch "\bSuccess\b") {
                throw "Не удалось установить APK после переустановки (код $LASTEXITCODE): $retryOut"
            }
        }

        # Проверяем фактически установленную версию пакета на эмуляторе.
        $dumpOut = ((Invoke-Adb @("-s", $emuSerial, "shell", "dumpsys", "package", "ru.reederfb.app")) -join "`n")
        $instCode = if ($dumpOut -match "versionCode=(\d+)") { $Matches[1] } else { $null }
        $instName = if ($dumpOut -match "versionName=([^\s]+)") { $Matches[1] } else { $null }
        $lastUpd = if ($dumpOut -match "lastUpdateTime=([^\r\n]+)") { $Matches[1].Trim() } else { "неизвестно" }
        Write-Host ("Установлено на {0}: versionName={1}, versionCode={2}, lastUpdateTime={3}" -f $emuSerial, $instName, $instCode, $lastUpd) -ForegroundColor Green

        if ($expectedCode -and $instCode -and $instCode -ne $expectedCode) {
            throw "Несовпадение версии после установки! Ожидалось versionCode=$expectedCode ($expectedName), установлено versionCode=$instCode ($instName)."
        }

        Write-Host "Запуск приложения reederFB (полный перезапуск процесса)..." -ForegroundColor Green
        $startOut = ((Invoke-Adb @("-s", $emuSerial, "shell", "am", "start", "-W", "-S", "-n", "ru.reederfb.app/.MainActivity")) -join "`n").Trim()
        if ($startOut) { Write-Host $startOut }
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
