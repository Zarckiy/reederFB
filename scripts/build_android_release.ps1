# Релизная сборка Android App Bundle (.aab) для публикации reederFB в Google Play.
# Использует только локальные инструменты (JDK 21, Android SDK, кэш Gradle) из E:\VS\reederFB\.
# Параметр -AllowUnsigned позволяет выполнить тестовую сборку и аудит без upload keystore.

param(
    [switch]$AllowUnsigned
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

try {
    $env:JAVA_HOME = Join-Path $ProjectRoot "tools\jdk-21"
    $env:ANDROID_HOME = Join-Path $ProjectRoot "tools\android-sdk"
    $env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
    $env:ANDROID_USER_HOME = Join-Path $ProjectRoot "tools\android-home"
    $env:GRADLE_USER_HOME = Join-Path $ProjectRoot ".cache\gradle"
    $env:npm_config_cache = Join-Path $ProjectRoot ".cache\npm"
    $env:PATH = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\platform-tools;$env:PATH"

    # Подключаем окружение Node.js через fnm, если скрипт запущен из .bat с флагом -NoProfile.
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
        throw "Не найден npm / Node.js в PATH (проверьте установку Node.js или fnm)."
    }

    New-Item -ItemType Directory -Force -Path $env:GRADLE_USER_HOME, $env:ANDROID_USER_HOME | Out-Null

    $KeystoreProps = Join-Path $ProjectRoot "frontend\android\keystore.properties"
    if (-not (Test-Path $KeystoreProps)) {
        Write-Host "`n[ВНИМАНИЕ] Не найден файл подписи: $KeystoreProps" -ForegroundColor Yellow
        Write-Host "Для публикации в Google Play создайте upload keystore и заполните keystore.properties:" -ForegroundColor Yellow
        Write-Host "  1) & `"$env:JAVA_HOME\bin\keytool.exe`" -genkeypair -v -storetype PKCS12 -keystore keys\reederfb-upload.jks -alias reederfb-upload -keyalg RSA -keysize 2048 -validity 10000"
        Write-Host "  2) Скопируйте frontend\android\keystore.properties.example -> frontend\android\keystore.properties"
        Write-Host "  3) Заполните storeFile, storePassword, keyAlias, keyPassword.`n"
        if (-not $AllowUnsigned) {
            throw "Сборка отменена: отсутствует keystore.properties (используйте -AllowUnsigned для тестовой проверки)."
        }
        Write-Host "Продолжаю тестовую неподписанную сборку (-AllowUnsigned)..." -ForegroundColor Yellow
    }

    Write-Host "[0/5] Синхронизация общих словарей Windows -> Android..." -ForegroundColor Cyan
    $SharedStressSrc = Join-Path $ProjectRoot "models\ru_stress_dict.tsv"
    $AndroidStressDst = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\ru_stress_dict.tsv"
    if (Test-Path $SharedStressSrc) { Copy-Item -Force $SharedStressSrc $AndroidStressDst }

    $SharedHomoSrc = Join-Path $ProjectRoot "models\ru_homographs.json"
    $AndroidHomoDst = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\ru_homographs.json"
    if (Test-Path $SharedHomoSrc) { Copy-Item -Force $SharedHomoSrc $AndroidHomoDst }

    $SharedSurnSrc = Join-Path $ProjectRoot "models\ru_surnames.tsv"
    $AndroidSurnDst = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\ru_surnames.tsv"
    if (Test-Path $SharedSurnSrc) { Copy-Item -Force $SharedSurnSrc $AndroidSurnDst }

    $SharedDictSrc = Join-Path $ProjectRoot "data\dictionary.json"
    $AndroidDictDst = Join-Path $ProjectRoot "frontend\public\shared-dictionary.json"
    if (Test-Path $SharedDictSrc) { Copy-Item -Force $SharedDictSrc $AndroidDictDst }

    Write-Host "[1/5] Проверка ONNX-модели Silero v5 в assets/models/..." -ForegroundColor Cyan
    $OnnxModel = Join-Path $ProjectRoot "frontend\android\app\src\main\assets\models\v5_cis_base_nostress.onnx"
    if (-not (Test-Path $OnnxModel)) {
        throw "Не найдена модель $OnnxModel. Сначала запустите scripts\export_silero_to_onnx.py."
    }

    Write-Host "[2/5] Сборка Angular 21 (продакшн-бандл reeder-fb)..." -ForegroundColor Cyan
    Set-Location (Join-Path $ProjectRoot "frontend")
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "Сборка Angular reeder-fb завершилась с кодом $LASTEXITCODE." }

    Write-Host "[3/5] Синхронизация Capacitor Android..." -ForegroundColor Cyan
    npx cap copy android
    if ($LASTEXITCODE -ne 0) { throw "Синхронизация npx cap copy android завершилась с кодом $LASTEXITCODE." }

    Write-Host "[4/5] Сборка релизного Android App Bundle (bundleRelease + R8)..." -ForegroundColor Cyan
    Set-Location (Join-Path $ProjectRoot "frontend\android")
    .\gradlew.bat bundleRelease
    if ($LASTEXITCODE -ne 0) { throw "Сборка Gradle bundleRelease завершилась с кодом $LASTEXITCODE." }

    $AabSrc = Join-Path $ProjectRoot "frontend\android\app\build\outputs\bundle\release\app-release.aab"
    if (-not (Test-Path $AabSrc)) {
        throw "Не найден ожидаемый артефакт: $AabSrc"
    }
    $AabDst = Join-Path $ProjectRoot "reederFB-release.aab"
    Copy-Item -Force $AabSrc $AabDst

    Write-Host "[5/5] Аудит выравнивания ELF 16 КБ и запрещённых артефактов внутри AAB..." -ForegroundColor Cyan
    # Разрешаем путь к интерпретатору Python для аудита ELF 16 КБ: REEDERFB_PYTHON -> .python_exe -> .venv -> python из PATH.
    $PythonExe = $null
    if ($env:REEDERFB_PYTHON -and (Test-Path -LiteralPath $env:REEDERFB_PYTHON)) {
        $PythonExe = $env:REEDERFB_PYTHON
    }
    if (-not $PythonExe) {
        $PythonCfg = Join-Path $ProjectRoot ".python_exe"
        if (Test-Path -LiteralPath $PythonCfg) {
            $CfgPath = (Get-Content -LiteralPath $PythonCfg -TotalCount 1 -Encoding UTF8).Trim()
            if ($CfgPath -and (Test-Path -LiteralPath $CfgPath)) { $PythonExe = $CfgPath }
        }
    }
    if (-not $PythonExe) {
        $LocalVenv = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        if (Test-Path -LiteralPath $LocalVenv) { $PythonExe = $LocalVenv }
    }
    if (-not $PythonExe) {
        $PathPy = Get-Command python -ErrorAction SilentlyContinue
        if ($PathPy) { $PythonExe = $PathPy.Source }
    }
    if (-not $PythonExe) {
        throw "Не найден Python для аудита AAB. Установите Python 3, создайте .venv или задайте REEDERFB_PYTHON."
    }
    $AuditCode = @"
import struct, sys, zipfile
aab = sys.argv[1]
bad_align = []
bad_files = []
so_count = 0
with zipfile.ZipFile(aab, 'r') as z:
    names = z.namelist()
    for n in names:
        low = n.lower()
        if any(f in low for f in ('libpytorch_jni.so', 'libfbjni.so', 'v5_cis_base_nostress.jit')):
            bad_files.append(n)
        if n.endswith('.so'):
            so_count += 1
            data = z.read(n)
            if data[:4] != b'\x7fELF':
                continue
            ei_class = data[4]
            if ei_class == 2:
                e_phoff = struct.unpack_from('<Q', data, 32)[0]
                e_phentsize, e_phnum = struct.unpack_from('<HH', data, 54)
                aligns = []
                for i in range(e_phnum):
                    off = e_phoff + i * e_phentsize
                    p_type = struct.unpack_from('<I', data, off)[0]
                    if p_type == 1:
                        aligns.append(struct.unpack_from('<Q', data, off + 48)[0])
            else:
                e_phoff = struct.unpack_from('<I', data, 28)[0]
                e_phentsize, e_phnum = struct.unpack_from('<HH', data, 42)
                aligns = []
                for i in range(e_phnum):
                    off = e_phoff + i * e_phentsize
                    p_type = struct.unpack_from('<I', data, off)[0]
                    if p_type == 1:
                        aligns.append(struct.unpack_from('<I', data, off + 28)[0])
            min_align = min(aligns) if aligns else 0
            status = '16KB OK' if min_align >= 16384 else f'FAIL ({min_align} B)'
            print(f'  ELF {status:14s} {n} ({len(data)/1024/1024:.2f} MB)')
            if min_align < 16384:
                bad_align.append((n, min_align))
if bad_files:
    print('ОШИБКА: обнаружены запрещённые файлы:', bad_files)
    sys.exit(2)
if bad_align:
    print('ОШИБКА: библиотеки без выравнивания 16 КБ:', bad_align)
    sys.exit(3)
print(f'Аудит AAB OK: проверено .so = {so_count}, все 16 КБ OK.')
"@
    & $PythonExe -c $AuditCode $AabDst
    if ($LASTEXITCODE -ne 0) {
        throw "Аудит AAB завершился с ошибкой (код $LASTEXITCODE)."
    }

    $SizeMb = [math]::Round((Get-Item $AabDst).Length / 1MB, 2)
    Write-Host "`n[ГОТОВО] Релизный Android App Bundle собран: $AabDst ($SizeMb МБ)" -ForegroundColor Green
    if (-not (Test-Path $KeystoreProps)) {
        Write-Host "[ПРИМЕЧАНИЕ] Сборка НЕ подписана (режим -AllowUnsigned). Для загрузки в Google Play создайте keystore.properties." -ForegroundColor Yellow
    }
} catch {
    Write-Host "`n[ОШИБКА СБОРКИ] $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ScriptStackTrace) {
        Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray
    }
    exit 1
}
