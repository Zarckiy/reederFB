# Шаг 0b: отбор, аудит и выгрузка художественного чтеца из OpenSLR 96 (Russian LibriSpeech, Public Domain).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# Разрешаем путь к интерпретатору Python: REEDERFB_PYTHON -> .python_exe -> .venv -> python из PATH.
$py = $null
if ($env:REEDERFB_PYTHON -and (Test-Path -LiteralPath $env:REEDERFB_PYTHON)) { $py = $env:REEDERFB_PYTHON }
if (-not $py) {
    $pyCfg = Join-Path $root '.python_exe'
    if (Test-Path -LiteralPath $pyCfg) {
        $cfgPath = (Get-Content -LiteralPath $pyCfg -TotalCount 1 -Encoding UTF8).Trim()
        if ($cfgPath -and (Test-Path -LiteralPath $cfgPath)) { $py = $cfgPath }
    }
}
if (-not $py) {
    $localVenv = Join-Path $root '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localVenv) { $py = $localVenv }
}
if (-not $py) {
    $pathPy = Get-Command python -ErrorAction SilentlyContinue
    if ($pathPy) { $py = $pathPy.Source }
}
if (-not $py) {
    Write-Host '[ОШИБКА] Не найден Python. Создайте .venv, укажите REEDERFB_PYTHON или локальный файл .python_exe.' -ForegroundColor Red
    exit 1
}
$env:PYTHONPATH = $root
$env:PYTHONUTF8 = '1'

Write-Host '=== Шаг 0b: Отбор художественного чтеца OpenSLR 96 (Russian LibriSpeech, Public Domain) ===' -ForegroundColor Cyan
Write-Host '  [1] Показать список мужских чтецов и их книг'
Write-Host '  [2] Скачать превью 4 мужских train-чтецов (до и после шумодава) в ruls_previews\'
Write-Host '  [3] Выгрузить выбранного чтеца по ID в training\datasets\'
$mode = Read-Host 'Выберите режим [1/2/3, по умолчанию 2]'
if ([string]::IsNullOrWhiteSpace($mode)) { $mode = '2' }

if ($mode -eq '1') {
    & $py "$root\training\fetch_ruls_speaker.py" --list-only --gender M
} elseif ($mode -eq '2') {
    & $py "$root\training\fetch_ruls_speaker.py" --audition
} else {
    $rid = Read-Host 'ID чтеца из OpenSLR 96 (например 295, 8169, 13587, 8086)'
    if ([string]::IsNullOrWhiteSpace($rid)) {
        Write-Host '[ОШИБКА] Не указан ID чтеца.' -ForegroundColor Red
        exit 1
    }
    $vname = Read-Host "Имя датасета (по умолчанию ruls_$rid)"
    if ([string]::IsNullOrWhiteSpace($vname)) { $vname = "ruls_$rid" }
    $hrs = Read-Host 'Максимум часов аудио (по умолчанию 4.0)'
    if ([string]::IsNullOrWhiteSpace($hrs)) { $hrs = '4.0' }
    & $py "$root\training\fetch_ruls_speaker.py" --reader-id $rid --voice-name $vname --max-hours $hrs --sample-rate 22050
}
exit $LASTEXITCODE
