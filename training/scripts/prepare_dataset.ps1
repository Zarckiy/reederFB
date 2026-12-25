# Шаг 1: подготовка датасета (очистка, silero-stress + ru_ipa_g2p.py -> dataset.jsonl + config.json).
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

Write-Host '=== Шаг 1: Подготовка обучающего датасета (ru_ipa_g2p, без espeak-ng) ===' -ForegroundColor Cyan
$vname = Read-Host 'Имя датасета из training\datasets\ (по умолчанию cc0_male_sp1)'
if ([string]::IsNullOrWhiteSpace($vname)) { $vname = 'cc0_male_sp1' }
$sr = Read-Host 'Частота дискретизации [22050 для fine-tune / 48000 для обучения с нуля, по умолчанию 22050]'
if ([string]::IsNullOrWhiteSpace($sr)) { $sr = '22050' }

$srcDir = Join-Path $root "training\datasets\$vname"
$outDir = Join-Path $root "training\datasets\${vname}_prepared_${sr}"
if (-not (Test-Path (Join-Path $srcDir 'metadata.csv'))) {
    Write-Host "[ОШИБКА] Не найден $srcDir\metadata.csv. Сначала запустите 0_fetch_cc0_speaker.bat." -ForegroundColor Red
    exit 1
}

& $py "$root\training\prepare_dataset.py" --ljspeech $srcDir --output-dir $outDir --voice-name $vname --sample-rate $sr
exit $LASTEXITCODE