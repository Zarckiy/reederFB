# Шаг 3: экспорт обученного чекпоинта в ONNX + валидация + установка в reederFB.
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

Write-Host '=== Шаг 3: Экспорт обученного голоса в ONNX для Windows + Android ===' -ForegroundColor Cyan
$vname = Read-Host 'Имя голоса (по умолчанию webinar_1431ab63)'
if ([string]::IsNullOrWhiteSpace($vname)) { $vname = 'webinar_1431ab63' }
$sr = Read-Host 'Частота прогона [22050 / 48000, по умолчанию 22050]'
if ([string]::IsNullOrWhiteSpace($sr)) { $sr = '22050' }
$displayName = Read-Host 'Название голоса в списке дикторов (по умолчанию Диктор 1431 (ONNX · MIT))'
if ([string]::IsNullOrWhiteSpace($displayName)) { $displayName = 'Диктор 1431 (ONNX · MIT)' }

$runDir = Join-Path $root "training\runs\${vname}_${sr}"
# В GAN (VITS + HiFi-GAN) последний обученный чекпоинт last.pt всегда точнее и чище раннего best.pt по L1 mel.
$ckpt = Join-Path $runDir 'last.pt'
if (-not (Test-Path $ckpt)) {
    $ckpt = Join-Path $runDir 'best.pt'
}
if (-not (Test-Path $ckpt)) {
    Write-Host "[ОШИБКА] Не найден last.pt или best.pt в $runDir." -ForegroundColor Red
    exit 1
}

$outDir = Join-Path $runDir 'exported_onnx'
$voiceId = "ru_RU-${vname}"
& $py "$root\training\export_onnx.py" --ckpt $ckpt --out-dir $outDir --voice-id $voiceId --name $displayName --gender male --license "MIT" --install
exit $LASTEXITCODE