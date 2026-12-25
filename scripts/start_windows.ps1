# Офлайн-запуск Windows-версии читалки и генератора аудиокниг reederFB.
# Использует собранный Angular 22 фронтенд и локальный FastAPI + Silero v5 (MIT).
# Открывает интерфейс в отдельном десктопном окне (Edge/Chrome --app).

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

    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:HF_HUB_DISABLE_TELEMETRY = "1"

    $DistIndex = Join-Path $ProjectRoot "frontend\dist\reeder-fb\browser\index.html"
    $BuildVer = if (Test-Path $DistIndex) { (Get-Item $DistIndex).LastWriteTimeUtc.ToString("yyyyMMddHHmmss") } else { "1" }
    $Url = "http://127.0.0.1:8790/?v=$BuildVer"
    Write-Host "Запуск reederFB (Windows) на $Url..." -ForegroundColor Green

    # Открываем читалку как отдельное десктопное окно (Edge/Chrome --app) или в браузере по умолчанию.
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
    Start-Process -FilePath `$browser -ArgumentList '--app=$Url', '--window-size=1360,880'
} else {
    Start-Process '$Url'
}
"@
    Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", $OpenScript

    & $VenvPython -m uvicorn backend.server:app --host 127.0.0.1 --port 8790
    if ($LASTEXITCODE -ne 0) {
        throw "Сервер backend.server завершился с кодом $LASTEXITCODE."
    }
    Read-Host "Сервер остановлен. Нажмите Enter для закрытия окна"
} catch {
    Write-Host "`n[ОШИБКА ЗАПУСКА] $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ScriptStackTrace) {
        Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray
    }
    exit 1
}