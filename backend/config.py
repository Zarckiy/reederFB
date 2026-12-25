"""Конфигурация путей, голосов Silero v5 (MIT), пресетов эквалайзера и настроек reederFB.

Все рабочие каталоги, модели, книги, аудиокниги и кэши хранятся строго внутри
корневой папки проекта.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Корневая директория проекта reederFB.
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
BOOKS_DIR = BASE_DIR / "books"
AUDIOBOOKS_DIR = BASE_DIR / "audiobooks"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
PARSED_BOOKS_DIR = DATA_DIR / "parsed_books"
# Персональные сценарии раздела «Аудиоспектакль» (отдельный JSON на каждую книгу).
DRAMA_SCRIPTS_DIR = DATA_DIR / "drama_scripts"
# Профили манеры чтения дикторов, извлечённые из аудиозаписей (Вариант 1).
VOICE_STYLES_DIR = DATA_DIR / "voice_styles"
# Локальная папка подключаемых ONNX VITS голосов (CC0 / пользовательские модели).
ONNX_VOICES_DIR = MODELS_DIR / "onnx_voices"
# Портативный бинарник llama.cpp (MIT, Windows CUDA) и локальные GGUF-модели для ИИ-режиссёра.
LLAMA_TOOLS_DIR = BASE_DIR / "tools" / "llama"
LLM_MODELS_DIR = MODELS_DIR / "llm"
# Студийный TTS Fun-CosyVoice3-0.5B (Apache-2.0, только Windows CUDA) и пользовательские эталоны голосов.
COSYVOICE_TOOLS_DIR = BASE_DIR / "tools" / "cosyvoice"
COSYVOICE_MODEL_DIR = MODELS_DIR / "cosyvoice3"
STUDIO_VOICES_DIR = DATA_DIR / "studio_voices"
# Офлайн-модель ASR GigaAM-v3-CTC (MIT, ONNX CPU) для 2-ступенчатой верификации студийного синтеза.
ASR_MODELS_DIR = MODELS_DIR / "asr"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist" / "reeder-fb" / "browser"
DICT_EDITOR_DIST_DIR = BASE_DIR / "frontend" / "dist" / "dict-editor" / "browser"

SILERO_MODEL_PATH = MODELS_DIR / "v5_cis_base.pt"
SILERO_JIT_PATH = MODELS_DIR / "v5_cis_base_nostress.jit"
# Единый общий словарь ударений и ёфикации для Windows (FastAPI) и Android (APK assets).
STRESS_DICT_PATH = MODELS_DIR / "ru_stress_dict.tsv"
USER_STRESS_OVERRIDES_PATH = MODELS_DIR / "user_stress_overrides.tsv"
ANDROID_STRESS_DICT_PATH = (
    BASE_DIR / "frontend" / "android" / "app" / "src" / "main" / "assets" / "models" / "ru_stress_dict.tsv"
)
# Единый контекстный словарь омографов («его глаза́» vs «нет гла́за») для Windows и Android.
HOMOGRAPHS_PATH = MODELS_DIR / "ru_homographs.json"
ANDROID_HOMOGRAPHS_PATH = (
    BASE_DIR / "frontend" / "android" / "app" / "src" / "main" / "assets" / "models" / "ru_homographs.json"
)
# Единый словарь имён и фамилий по основам с автосклонением для Windows и Android.
SURNAMES_PATH = MODELS_DIR / "ru_surnames.tsv"
ANDROID_SURNAMES_PATH = (
    BASE_DIR / "frontend" / "android" / "app" / "src" / "main" / "assets" / "models" / "ru_surnames.tsv"
)
# Локальный персональный слой фамилий пользователя из читалки (имеет приоритет над models/ru_surnames.tsv).
USER_SURNAMES_PATH = DATA_DIR / "user_surnames.tsv"
# Зеркало общего словаря замен и аббревиатур для сборки Android-приложения.
SHARED_ANDROID_DICTIONARY_PATH = BASE_DIR / "frontend" / "public" / "shared-dictionary.json"
SETTINGS_PATH = DATA_DIR / "settings.json"
DICTIONARY_PATH = DATA_DIR / "dictionary.json"
LIBRARY_PATH = DATA_DIR / "library.json"
# Отдельный компактный файл изменяемых позиций чтения, закладок и настроек голоса книг,
# чтобы PUT /api/books/{id}/progress не переписывал 5+ МБ library.json с base64-обложками.
PROGRESS_PATH = DATA_DIR / "progress.json"
# Единая междвижковая блокировка CUDA для SileroBookEngine и StudioCosyVoiceEngine.
# Гарантирует, что Silero не обратится к GPU во время захвата CUDAGraph или инференса CosyVoice 3.0.
CUDA_LOCK = threading.RLock()
# Конфигурация OpenAI-совместимого LLM-режиссёра (локальный llama-server/Ollama или BYOK API).
LLM_DIRECTOR_CONFIG_PATH = DATA_DIR / "llm_director.json"

# Полный список русских женских и мужских дикторов пакета Silero v5_cis_base (MIT).
SILERO_SPEAKERS: list[dict[str, str]] = [
    {"id": "ru_ekaterina", "gender": "female", "name": "Екатерина — чистый дикторский", "hint": "Чёткая русская дикция, комфортна для длительного чтения книг."},
    {"id": "ru_vika", "gender": "female", "name": "Вика — мягкий голос девушки", "hint": "Тёплый и естественный тембр молодой девушки."},
    {"id": "ru_oksana", "gender": "female", "name": "Оксана — спокойный ровный", "hint": "Спокойный голос без резких интонационных скачков."},
    {"id": "ru_karina", "gender": "female", "name": "Карина — выразительный женский", "hint": "Живая художественная подача."},
    {"id": "ru_albina", "gender": "female", "name": "Альбина — чёткий нейтральный", "hint": "Сдержанный книжный тембр."},
    {"id": "ru_alfia", "gender": "female", "name": "Альфия — тёплый спокойный", "hint": "Мягкий голос для спокойного прослушивания перед сном."},
    {"id": "ru_alfia2", "gender": "female", "name": "Альфия 2 — альтернативный", "hint": "Второй вариант тембра Альфии."},
    {"id": "ru_aigul", "gender": "female", "name": "Айгуль — светлый женский", "hint": "Лёгкий и разборчивый тембр."},
    {"id": "ru_ramilia", "gender": "female", "name": "Рамиля — плавный дикторский", "hint": "Плавная повествовательная подача."},
    {"id": "ru_zara", "gender": "female", "name": "Зара — глубокий женский", "hint": "Более низкий и бархатный женский голос."},
    {"id": "ru_zinaida", "gender": "female", "name": "Зинаида — уверенный зрелый", "hint": "Классический дикторский голос."},
    {"id": "ru_alexandr", "gender": "male", "name": "Александр — мужской дикторский", "hint": "Чёткий и естественный мужской голос для аудиокниг."},
    {"id": "ru_dmitriy", "gender": "male", "name": "Дмитрий — спокойный баритон", "hint": "Ровный, приятный мужской баритон."},
    {"id": "ru_igor", "gender": "male", "name": "Игорь — строгий мужской", "hint": "Собранный тембр для нон-фикшна и фантастики."},
    {"id": "ru_roman", "gender": "male", "name": "Роман — мягкий мужской", "hint": "Спокойная повествовательная интонация."},
    {"id": "ru_bogdan", "gender": "male", "name": "Богдан — выразительный мужской", "hint": "Плотный тембр с хорошей дикцией."},
    {"id": "ru_eduard", "gender": "male", "name": "Эдуард — глубокий бас", "hint": "Низкий солидный мужской голос."},
    {"id": "ru_safarhuja", "gender": "male", "name": "Сафархужа — сверхглубокий бас", "hint": "Очень низкий густой мужской бас с мягкой подачей."},
    {"id": "ru_kejilgan", "gender": "male", "name": "Кейилган — низкий бас-баритон", "hint": "Глубокий спокойный бас-баритон с ровным ритмом."},
    {"id": "ru_miyau", "gender": "male", "name": "Мияу — мягкий низкий баритон", "hint": "Мягкий низкий мужской голос для художественной прозы."},
    {"id": "bel_anatoliy", "gender": "male", "name": "Анатолий — тёплый баритон", "hint": "Уверенный бархатный баритон (Silero v5)."},
    {"id": "ru_marat", "gender": "male", "name": "Марат — спокойный баритон", "hint": "Сдержанный уравновешенный мужской тембр."},
    {"id": "ru_sibday", "gender": "male", "name": "Сибдай — мягкий мужской", "hint": "Неторопливый мягкий мужской голос для длительного чтения."},
    {"id": "ru_gamat", "gender": "male", "name": "Гамат — выразительный мужской", "hint": "Лёгкий и живой мужской тенор."},
]

# Готовые пресеты голосового DSP-эквалайзера (женские, мужские, робот, рация).
EQ_PRESETS: list[dict[str, Any]] = [
    {
        "id": "flat",
        "name": "Ровный (без EQ)",
        "description": "Оригинальное звучание Silero v5 без обработки.",
        "eq_enabled": False,
        "eq_highpass_hz": 0,
        "eq_low_db": 0.0,
        "eq_mid_db": 0.0,
        "eq_presence_db": 0.0,
        "eq_air_db": 0.0,
        "eq_compression": 0,
        "eq_pitch_semitones": 0.0,
        "eq_robot_amount": 0,
        "recommended_speaker": None,
    },
    {
        "id": "audiobook_female",
        "name": "Аудиокнига (девушка)",
        "description": "Мягкий, комфортный для ушей студийный звук без утомляющих шипящих.",
        "eq_enabled": True,
        "eq_highpass_hz": 80,
        "eq_low_db": 2.0,
        "eq_mid_db": -2.0,
        "eq_presence_db": 2.0,
        "eq_air_db": -1.0,
        "eq_compression": 30,
        "eq_pitch_semitones": -0.3,
        "eq_robot_amount": 0,
        "recommended_speaker": "ru_vika",
    },
    {
        "id": "studio_female",
        "name": "Студийный диктор (женский)",
        "description": "Чёткая дикция, плотный звук и аккуратная студийная яркость.",
        "eq_enabled": True,
        "eq_highpass_hz": 90,
        "eq_low_db": 1.5,
        "eq_mid_db": -2.5,
        "eq_presence_db": 3.0,
        "eq_air_db": 1.5,
        "eq_compression": 35,
        "eq_pitch_semitones": 0.0,
        "eq_robot_amount": 0,
        "recommended_speaker": "ru_ekaterina",
    },
    {
        "id": "male_baritone",
        "name": "Мужчина — диктор (баритон)",
        "description": "Тёплый грудной баритон для художественной литературы и нон-фикшна.",
        "eq_enabled": True,
        "eq_highpass_hz": 65,
        "eq_low_db": 4.0,
        "eq_mid_db": -2.0,
        "eq_presence_db": 2.5,
        "eq_air_db": 0.5,
        "eq_compression": 40,
        "eq_pitch_semitones": -1.0,
        "eq_robot_amount": 0,
        "recommended_speaker": "ru_dmitriy",
    },
    {
        "id": "male_deep",
        "name": "Мужчина — глубокий бас",
        "description": "Низкий насыщенный мужской тембр с усилением низа.",
        "eq_enabled": True,
        "eq_highpass_hz": 55,
        "eq_low_db": 5.5,
        "eq_mid_db": -1.5,
        "eq_presence_db": 2.5,
        "eq_air_db": -0.5,
        "eq_compression": 50,
        "eq_pitch_semitones": -3.0,
        "eq_robot_amount": 0,
        "recommended_speaker": "ru_eduard",
    },
    {
        "id": "robot_ai",
        "name": "Робот — ИИ-рассказчик",
        "description": "Чистый кибер-голос с металлическим резонансом и 100% разборчивостью.",
        "eq_enabled": True,
        "eq_highpass_hz": 150,
        "eq_low_db": -2.0,
        "eq_mid_db": -3.0,
        "eq_presence_db": 5.0,
        "eq_air_db": 2.0,
        "eq_compression": 65,
        "eq_pitch_semitones": -1.0,
        "eq_robot_amount": 55,
        "recommended_speaker": "ru_ekaterina",
    },
    {
        "id": "robot_cyborg",
        "name": "Робот — тяжёлый киборг",
        "description": "Низкий синтетический голос промышленного робота.",
        "eq_enabled": True,
        "eq_highpass_hz": 90,
        "eq_low_db": 3.5,
        "eq_mid_db": -2.5,
        "eq_presence_db": 4.5,
        "eq_air_db": -2.5,
        "eq_compression": 75,
        "eq_pitch_semitones": -3.5,
        "eq_robot_amount": 80,
        "recommended_speaker": "ru_alexandr",
    },
    {
        "id": "radio_intercom",
        "name": "Рация / Интерком",
        "description": "Узкополосный атмосферный эффект радиосвязи.",
        "eq_enabled": True,
        "eq_highpass_hz": 280,
        "eq_low_db": -6.0,
        "eq_mid_db": 2.0,
        "eq_presence_db": 5.5,
        "eq_air_db": -9.0,
        "eq_compression": 70,
        "eq_pitch_semitones": 0.0,
        "eq_robot_amount": 15,
        "recommended_speaker": None,
    },
]


@dataclass
class ReaderSettings:
    """Сохраняемые пользовательские настройки читалки, голоса и эквалайзера."""

    speaker: str = "ru_ekaterina"
    sample_rate: int = 48000
    silero_rate: str = "medium"
    silero_pitch: str = "medium"
    auto_stress: bool = True
    convert_numbers: bool = True
    paragraph_pause_ms: int = 750
    period_pause_ms: int = 460
    comma_pause_ms: int = 200
    dash_pause_ms: int = 320
    exclamation_pause_ms: int = 480
    semicolon_pause_ms: int = 280
    intonation_excl_amount: int = 65
    intonation_quest_amount: int = 65
    # 5-точечный интонационный контур повествовательных фраз в полутонах (из профиля диктора).
    narrative_contour_st: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    font_size_px: int = 18
    eq_enabled: bool = True
    eq_preset: str = "audiobook_female"
    eq_highpass_hz: int = 80
    eq_low_db: float = 2.0
    eq_mid_db: float = -2.0
    eq_presence_db: float = 2.0
    eq_air_db: float = -1.0
    eq_compression: int = 30
    eq_pitch_semitones: float = -0.3
    eq_robot_amount: int = 0


def ensure_directories() -> None:
    """Создаёт все рабочие каталоги reederFB при первом запуске."""
    for directory in (
        MODELS_DIR,
        BOOKS_DIR,
        AUDIOBOOKS_DIR,
        DATA_DIR,
        LOGS_DIR,
        PARSED_BOOKS_DIR,
        DRAMA_SCRIPTS_DIR,
        VOICE_STYLES_DIR,
        ONNX_VOICES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_settings() -> ReaderSettings:
    """Загружает настройки читалки из settings.json или создаёт значения по умолчанию."""
    ensure_directories()
    if not SETTINGS_PATH.exists():
        cfg = ReaderSettings()
        save_settings(cfg)
        return cfg

    try:
        raw: dict[str, Any] = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        defaults = asdict(ReaderSettings())
        defaults.update({k: v for k, v in raw.items() if k in defaults})
        return ReaderSettings(**defaults)
    except (OSError, json.JSONDecodeError, TypeError):
        return ReaderSettings()


def save_settings(cfg: ReaderSettings) -> None:
    """Сохраняет настройки читалки в settings.json в кодировке UTF-8."""
    ensure_directories()
    SETTINGS_PATH.write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
