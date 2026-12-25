# Шаг 0: автоматический отбор и выгрузка лучшего мужского диктора CC0-1.0 из Common Voice 22.0 RU.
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

Write-Host '=== Шаг 0: Отбор мужского диктора CC0-1.0 (Common Voice 22.0 RU) ===' -ForegroundColor Cyan
Write-Host '  [1] Показать топ-10 мужских дикторов (быстро, без скачивания аудио)'
Write-Host '  [2] Прослушать превью топ-5 кандидатов (скачает ru_train_0.tar ~934 МБ и оценит SNR)'
Write-Host '  [3] Выгрузить выбранного диктора в training\datasets\cc0_male_sp1\'
$mode = Read-Host 'Выберите режим [1/2/3, по умолчанию 3]'
if ([string]::IsNullOrWhiteSpace($mode)) { $mode = '3' }

if ($mode -eq '1') {
    & $py "$root\training\fetch_cc0_speaker.py" --gender male --splits train,dev,test --list-only
} elseif ($mode -eq '2') {
    & $py "$root\training\fetch_cc0_speaker.py" --gender male --splits train,dev,test --audition-top 5
} else {
    $rank = Read-Host 'Номер диктора из рейтинга (по умолчанию 1)'
    if ([string]::IsNullOrWhiteSpace($rank)) { $rank = '1' }
    $vname = Read-Host 'Имя датасета (по умолчанию cc0_male_sp1)'
    if ([string]::IsNullOrWhiteSpace($vname)) { $vname = 'cc0_male_sp1' }
    & $py "$root\training\fetch_cc0_speaker.py" --gender male --splits train,dev,test --speaker-rank $rank --voice-name $vname --sample-rate 22050
}
exit $LASTEXITCODE