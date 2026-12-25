# reederFB

Полностью офлайн-читалка и синтезатор аудиокниг для форматов `.fb2`, `.fb2.zip` и `.txt` (Windows + Android).

Android-версия (`ru.reederfb.app`, `v1.2.0`) работает без разрешения `android.permission.INTERNET`, без рекламы, аналитики и сбора персональных данных. Весь синтез речи, расстановка ударений и хранение книг выполняются локально на устройстве.

## Возможности

- **Читалка и библиотека:** поддержка `.fb2`, `.fb2.zip` (через чистый ESM-пакет `fflate`) и `.txt`, оглавление, подсветка и автопрокрутка читаемого абзаца, закладки и сохранение позиции.
- **Офлайн-синтез речи Silero TTS v5 (MIT):**
  - **Windows:** локальный FastAPI-бэкенд (порт `8790`) + `models/v5_cis_base.pt` (CUDA/CPU, 48 кГц) + `silero-stress`.
  - **Android:** единый `com.microsoft.onnxruntime:onnxruntime-android:1.23.2` (MIT, выравнивание ELF **16 КБ**, `compileSdk`/`targetSdk 36`, `minSdk 24`) + экспортированная модель `v5_cis_base_nostress.onnx` (92 МБ) и встроенные словари ударений без PyTorch Android.
- **Ударения, ёфикация и омографы:** нейросеть `silero-stress` (включая Java-порт `AccentorNgram` на Android), словарь исключений `ru_stress_dict.tsv`, контекстные правила омографов (включая `все`/`всё`), персональный словарь фамилий и отдельный редактор словаря (`dict_editor/`).
- **Режим «Аудиоспектакль»:** автоматическая разметка диалогов, персонажей и реплик с распределением ролей по голосам; на Windows дополнительно поддерживается опциональный локальный LLM-режиссёр (`llama.cpp` + `Qwen3-8B`).
- **Голосовой DSP-эквалайзер:** 4-полосный параметрический EQ, фильтр среза низов, компрессор, сдвиг тона, пресеты тембра и тонкая настройка пауз/интонаций.
- **Фоновое воспроизведение на Android:** `ReaderAudioService` (`Foreground Service` типа `mediaPlayback`, `MediaSessionCompat`, `AudioFocus`, `WAKE_LOCK`, таймер сна).
- **Экспорт аудиокниг:** сохранение глав или всей книги в WAV / M4B.
- **Дополнительные ONNX VITS-голоса:** поддержка собственного русского IPA G2P (`ru_ipa_g2p.py` / `RussianIpaG2p.java`) без `espeak-ng` (GPL) и лицензионно чистых моделей (`CC0-1.0`).

## Структура репозитория

```text
reederFB/
├── backend/              # Windows FastAPI-бэкенд, TTS, DSP, парсер FB2, омографы, экспорт M4B/WAV
├── frontend/             # Angular 22 (standalone-компоненты) + Capacitor Android
│   └── android/          # Нативный Android-проект (Java 21, SDK 36, ONNX Runtime 1.23.2)
├── dict_editor/          # Конфигурация отдельного редактора словаря (порт 8791)
├── scripts/              # PowerShell-скрипты запуска, сборки APK/AAB и экспорта Silero v5 в ONNX
├── training/             # Инструменты локальной подготовки датасетов и обучения ONNX VITS
├── docs/                 # Статическая страница и Политика конфиденциальности (GitHub Pages)
├── books/                # Демонстрационная книга demo_reederfb.fb2
├── LICENSE               # Лицензия MIT
└── THIRD_PARTY_NOTICES.md # Реестр сторонних библиотек, моделей и их лицензий
```

## Быстрый старт (Windows)

1. Создайте виртуальное окружение и установите зависимости:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   ```
   *(Для ускорения на NVIDIA GPU установите `torch` с нужным CUDA-индексом PyTorch. При использовании другого окружения задайте переменную `REEDERFB_PYTHON` или создайте локальный файл `.python_exe` с путём к `python.exe`.)*
2. Поместите модель Silero v5 `v5_cis_base.pt` в каталог `models/`.
3. Соберите фронтенд:
   ```powershell
   cd frontend
   npm ci
   npm run build
   npm run build:dict-editor
   ```
4. Запустите приложение скриптом `start_windows.bat` (откроется `http://127.0.0.1:8790`).

## Сборка Android (APK и AAB для Google Play)

Используются локальные JDK 21 (`tools/jdk-21`) и Android SDK 36 (`tools/android-sdk`).

1. **Экспорт Silero v5 в ONNX** (помещает `v5_cis_base_nostress.onnx` в `frontend/android/app/src/main/assets/models/`):
   ```powershell
   .\.venv\Scripts\python.exe scripts\export_silero_to_onnx.py
   ```
   > Не кладите `.gz`-файлы в `frontend/android/app/src/main/assets/models/`: AAPT2 автоматически распаковывает их и удаляет расширение.
2. **Debug APK** (раздельные сборки `arm64-v8a` и `x86_64`):
   ```powershell
   .\build_android.bat
   ```
3. **Релизный Android App Bundle (`.aab`)** с R8, проверкой выравнивания ELF 16 КБ и подписью:
   - скопируйте `frontend/android/keystore.properties.example` в `frontend/android/keystore.properties` и укажите ваш upload keystore (хранится вне Git);
   - запустите `build_android_release.bat` (или `scripts\build_android_release.ps1 -AllowUnsigned` для тестовой неподписанной проверки).

## Конфиденциальность и лицензии

- **Политика конфиденциальности (RU / EN):** https://zarckiy.github.io/reederFB/privacy-policy.html (исходник: `docs/privacy-policy.html`).
- **Лицензия кода проекта:** [MIT License](LICENSE).
- **Сторонние компоненты и модели:** см. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). В публичном APK/AAB разрешены только пермиссивные лицензии (`MIT`, `Apache-2.0`, `BSD`, `ISC`, `CC0-1.0`); компоненты под `GPL`/`LGPL`/`AGPL` (включая `espeak-ng`) и модели `CC-BY-NC*` исключены.
