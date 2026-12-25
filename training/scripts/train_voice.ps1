# Шаг 2: обучение / fine-tune VITS на RTX 4070 с защитой от гибернации и паузой по Ctrl+C.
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

Write-Host '=== Шаг 2: Обучение ONNX VITS-голоса (RTX 4070 CUDA, пауза Ctrl+C / автосейв 10 мин) ===' -ForegroundColor Cyan
$vname = Read-Host 'Имя голоса (по умолчанию webinar_1431ab63)'
if ([string]::IsNullOrWhiteSpace($vname)) { $vname = 'webinar_1431ab63' }
$sr = Read-Host 'Частота датасета [22050 / 48000, по умолчанию 22050]'
if ([string]::IsNullOrWhiteSpace($sr)) { $sr = '22050' }
$epochs = Read-Host 'Число эпох (по умолчанию 250; можно остановить Ctrl+C в любой момент и продолжить позже)'
if ([string]::IsNullOrWhiteSpace($epochs)) { $epochs = '250' }

$dsDir = Join-Path $root "training\datasets\${vname}_prepared_${sr}"
$runDir = Join-Path $root "training\runs\${vname}_${sr}"
if (-not (Test-Path (Join-Path $dsDir 'dataset.jsonl'))) {
    Write-Host "[ОШИБКА] Не найден $dsDir\dataset.jsonl. Сначала запустите 1_prepare_dataset.bat." -ForegroundColor Red
    exit 1
}

$extra = @()
if ([int]$sr -ge 44100) {
    Write-Host '[Режим] Частота >= 44100 Гц -> автоматический режим --from-scratch.' -ForegroundColor Yellow
    $extra += '--from-scratch'
}

Write-Host '[Подсказка] Для безопасной паузы нажмите Ctrl+C — сохранится last.pt, при повторном запуске работа продолжится с того же шага.' -ForegroundColor Green
& $py "$root\training\train_vits.py" --dataset-dir $dsDir --run-dir $runDir --epochs $epochs --save-every-minutes 10 --sample-every 25 @extra
exit $LASTEXITCODE