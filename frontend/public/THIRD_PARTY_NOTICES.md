# Лицензии сторонних компонентов (THIRD_PARTY_NOTICES)

Проект **reederFB** использует исключительно компоненты и модели с пермиссивными лицензиями (**MIT**, **Apache-2.0**, **BSD-3-Clause**, **CC0-1.0**), пригодными для свободного и коммерческого распространения Android APK и Windows-приложения без копилефтных ограничений (`GPL` / `LGPL` / `AGPL`) и без ограничений `Non-Commercial` (`CC-BY-NC`).

## Библиотеки и движки

| Компонент | Назначение | Лицензия | Правообладатель |
| :--- | :--- | :--- | :--- |
| **Angular 22** | Веб-интерфейс (Windows + Android WebView) | MIT | Google LLC |
| **Capacitor 8** | Мобильная оболочка Android | MIT | Ionic / Drifty Co. |
| **fflate** | Распаковка `.fb2.zip` в браузере/Android | MIT | Arjun Barrett |
| **AndroidX** (`appcompat`, `media`, `coordinatorlayout`, `core-splashscreen`) | Системные компоненты Android | Apache-2.0 | Google LLC |
| **PyTorch / PyTorch Android (`pytorch_android`)** | Исполнение TorchScript-модели Silero v5 | BSD-3-Clause | Meta Platforms, Inc. и контрибьюторы PyTorch |
| **ONNX Runtime (`onnxruntime`, `onnxruntime-android`)** | Исполнение ONNX VITS голосовых моделей | MIT | Microsoft Corporation |
| **FastAPI / Starlette / Uvicorn / Pydantic** | Локальный HTTP-сервер Windows | MIT / BSD-3-Clause | Соответствующие авторы |
| **NumPy / SciPy / SoundFile / Librosa** | Обработка аудио и DSP (Windows) | BSD-3-Clause / ISC | Соответствующие авторы |
| **faster-whisper / PyArrow** *(локальная студия обучения)* | Сегментация и чтение обучающих датасетов | MIT / Apache-2.0 | SYSTRAN / Apache Software Foundation |

## Голосовые модели и лингвистические данные

| Модель / ресурс | Назначение | Лицензия | Примечание |
| :--- | :--- | :--- | :--- |
| **Silero TTS `v5_cis_base`** (`v5_cis_base.pt`, `v5_cis_base_nostress.jit`) | Базовые русские голоса (Windows + Android) | MIT | Silero Team |
| **silero-stress** (`AccentorNgram`) | Автоматическая расстановка ударений и ёфикация | MIT | Silero Team |
| **Piper `ru_RU-dmitri-medium`** (загружаемый ONNX-голос) | Мужской русский голос ONNX | CC0-1.0 (Public Domain) | Open Home Foundation (`OHF-Voice/voice-datasets`) |
| **Piper `ru_RU-denis-medium`** (загружаемый ONNX-голос) | Мужской русский голос ONNX | CC0-1.0 (Public Domain) | Nabu Casa (`NabuCasa/voice-datasets`) |
| **TeraTTS/webinars** *(источник обучения)* | Обучающие записи дикторов (`Shkolkovo.online / bobr.video`) | MIT | ZeroAgency / TeraTTS / Shkolkovo.online |
| **Русский IPA G2P (`ru_ipa_g2p.py` / `RussianIpaG2p.java`)** | Преобразование акцентуированного текста в IPA без `espeak-ng` | Собственный код проекта | Не использует `espeak-ng` (GPLv3) |

## Политика исключений

В сборке и официальных каталогах проекта **запрещено** использовать:
- `espeak-ng` / `piper-phonemize` (GPLv3);
- модели с лицензией `CC-BY-NC*` (например, `ru_RU-ruslan-medium` — CC BY-NC-SA 4.0);
- модели с неустановленной лицензией датасета (`Unknown`, например `ru_RU-irina-medium`).
