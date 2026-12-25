# Запуск отдельного приложения «Редактор общего словаря reederFB» (порт 8791).
# Редактирует единые словари ударений, омографов, фамилий и замен для Windows и Android
# с просмотром транскрипции и воспроизведением звуком через локальный Silero TTS v5 (MIT).

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

try {
    # Разрешаем путь к интерпретатору Python: переменная REEDERFB_PYTHON -> .python_exe -> .venv -> python из PATH.
    $VenvPython = $null
    if ($env:REEDERFB_PYTHON -and (Test-Path -LiteralPath $env:REEDERFB_PYTHON)) {
        $VenvPython = $env:REEDERFB_PYTHON
    }
    if (-not $VenvPython) {
        $PythonCfg = Join-Path $ProjectRoot ".python_exe"
        if (Test-Path -LiteralPath $PythonCfg) {
            $CfgPath = (Get-Content -LiteralPath $PythonCfg -TotalCount 1 -Encoding UTF8).Trim()
            if ($CfgPath -and (Test-Path -LiteralPath $CfgPath)) { $VenvPython = $CfgPath }
        }
    }
    if (-not $VenvPython) {
        $LocalVenv = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        if (Test-Path -LiteralPath $LocalVenv) { $VenvPython = $LocalVenv }
    }
    if (-not $VenvPython) {
        $PathPy = Get-Command python -ErrorAction SilentlyContinue
        if ($PathPy) { $VenvPython = $PathPy.Source }
    }
    if (-not $VenvPython) {
        throw "Не найден Python. Создайте .venv, укажите путь в REEDERFB_PYTHON или в локальном файле .python_exe."
    }

    # Проверяем наличие собранного Angular 22 фронтенда редактора словаря.
    $DistIndex = Join-Path $ProjectRoot "frontend\dist\dict-editor\browser\index.html"
    if (-not (Test-Path $DistIndex)) {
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
            throw "Не найден npm / Node.js для сборки интерфейса dict-editor."
        }
        Write-Host "Сборка интерфейса редактора словаря (Angular 22)..." -ForegroundColor Cyan
        Push-Location (Join-Path $ProjectRoot "frontend")
        try {
            npm run build:dict-editor
            if ($LASTEXITCODE -ne 0) {
                throw "Сборка Angular-приложения dict-editor завершилась с кодом $LASTEXITCODE."
            }
        } finally {
            Pop-Location
        }
    }

    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:HF_HUB_DISABLE_TELEMETRY = "1"

    # Добавляем версию по mtime index.html, чтобы Edge/Chrome --app никогда не брал старый кэш.
    $BuildVer = if (Test-Path $DistIndex) { (Get-Item $DistIndex).LastWriteTimeUtc.ToString("yyyyMMddHHmmss") } else { "1" }
    $Url = "http://127.0.0.1:8791/?v=$BuildVer"
    Write-Host "Запуск редактора общего словаря reederFB на $Url..." -ForegroundColor Green

    # Открываем интерфейс как отдельное десктопное окно (Edge/Chrome --app) или в браузере по умолчанию.
    $OpenScript = @"
Start-Sleep -Seconds 2
`$candidates = @(
    (Get-Command msedge.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
    (Get-Command chrome.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    'C:\Program Files\Google\Chrome\Application\chrome.exe',
    'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
    (Join-Path `$env:LOCALAPPDATA 'Google\Chrome\Application\chrome.exe')
)
`$browser = `$candidates | Where-Object { `$_ -and (Test-Path `$_) } | Select-Object -First 1
if (`$browser) {
    Start-Process -FilePath `$browser -ArgumentList '--app=$Url', '--window-size=1280,820'
} else {
    Start-Process '$Url'
}
"@
    Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", $OpenScript

    & $VenvPython -m uvicorn dict_editor.server:app --host 127.0.0.1 --port 8791
    if ($LASTEXITCODE -ne 0) {
        throw "Сервер dict_editor.server завершился с кодом $LASTEXITCODE."
    }
    Read-Host "Редактор словаря остановлен. Нажмите Enter для закрытия окна"
} catch {
    Write-Host "`n[ОШИБКА ЗАПУСКА] $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ScriptStackTrace) {
        Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray
    }
    exit 1
}