"""Локальный FastAPI-сервер читалки и генератора аудиокниг reederFB (Windows).

Обслуживает:
- библиотеку книг FB2 / FB2.ZIP / TXT с сохранением позиции чтения и закладок;
- потоковую озвучку абзацев в реальном времени (Silero v5 MIT + silero-stress + DSP EQ);
- экспорт выбранной главы или всей книги в WAV-аудиокнигу в папку audiobooks/;
- собранный Angular 22 интерфейс по адресу http://127.0.0.1:8790.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .asr_verifier import shared_asr_verifier
from .audio_utils import (
    VoiceDSPConfig,
    apply_emotion_style,
    encode_wav_bytes,
    get_emotion_target_lufs,
    normalize_lufs,
    postprocess_audio,
    save_wav_file,
)
from .config import (
    AUDIOBOOKS_DIR,
    BOOKS_DIR,
    DRAMA_SCRIPTS_DIR,
    EQ_PRESETS,
    FRONTEND_DIST_DIR,
    LIBRARY_PATH,
    LOGS_DIR,
    PARSED_BOOKS_DIR,
    PROGRESS_PATH,
    SILERO_SPEAKERS,
    ReaderSettings,
    ensure_directories,
    load_settings,
    save_settings,
)
from .fb2_parser import parse_book_bytes
from .intonation import adjust_pauses_for_block, compute_inter_paragraph_pause_ms
from .llm_director import (
    LlmDirectorConfig,
    annotate_drama_with_llm,
    load_llm_director_config,
    save_llm_director_config,
    test_llm_connection,
)
from .logging_setup import (
    LOG_DOMAINS,
    configure_logging,
    get_log_context,
    get_logger,
    list_log_files,
    log_context,
    read_log_tail,
)
from .m4b_exporter import M4bChapterSpec, build_m4b_from_chapter_wavs, find_ffmpeg_executable
from .onnx_tts_engine import OnnxVitsBookEngine
from .studio_tts_engine import studio_engine
from .style_profiler import (
    analyze_voice_sample,
    delete_voice_style,
    list_voice_styles,
    save_voice_style,
)
from .surnames import shared_surnames
from .text_processor import (
    apply_russian_stress,
    load_dictionary,
    normalize_book_text,
    save_dictionary,
    slugify_filename,
)
from .tts_engine import SileroBookEngine

ensure_directories()
configure_logging()

_API_LOGGER = get_logger("reederfb.api")
_TTS_LOGGER = get_logger("reederfb.tts.silero")
_ONNX_LOGGER = get_logger("reederfb.tts.onnx")
_STUDIO_LOGGER = get_logger("reederfb.tts.studio")
_EXPORT_LOGGER = get_logger("reederfb.export")
_LLM_LOGGER = get_logger("reederfb.llm")
_LIB_LOGGER = get_logger("reederfb.library")

app = FastAPI(title="reederFB — Офлайн-читалка и аудиокниги FB2 (Silero v5 MIT)")
# Разрешаем локальный CORS для режима разработки Angular CLI (localhost:4200).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _request_context_middleware(request: Any, call_next: Any) -> Any:
    """Назначает сквозной req_id, логирует API-запросы и отключает кэш для index.html."""
    req_id = uuid.uuid4().hex[:8]
    method = str(getattr(request, "method", "GET"))
    path = str(getattr(getattr(request, "url", None), "path", ""))
    t0 = time.perf_counter()

    with log_context(f"req={req_id}"):
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _API_LOGGER.exception("Необработанная ошибка HTTP %s %s (%.0f мс)", method, path, elapsed_ms)
            raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-Id"] = req_id
        ct = response.headers.get("content-type", "")
        if "text/html" in ct:
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"

        if path.startswith("/api/"):
            status_code = int(getattr(response, "status_code", 200))
            is_polling = (
                method == "GET"
                and status_code < 400
                and (
                    (path.startswith("/api/export/") and not path.startswith("/api/export/logs"))
                    or path.startswith("/api/llm-director/job/")
                )
            )
            if not is_polling:
                if status_code >= 500:
                    _API_LOGGER.error("%s %s -> %d (%.0f мс)", method, path, status_code, elapsed_ms)
                elif status_code >= 400:
                    _API_LOGGER.warning("%s %s -> %d (%.0f мс)", method, path, status_code, elapsed_ms)
                else:
                    _API_LOGGER.info("%s %s -> %d (%.0f мс)", method, path, status_code, elapsed_ms)
        return response

engine = SileroBookEngine()
onnx_engine = OnnxVitsBookEngine()
_EXPORT_LOCK = threading.Lock()
_EXPORT_JOBS: dict[str, dict[str, Any]] = {}
_EXPORT_CONTROLS: dict[str, "_ExportJobControl"] = {}
_LLM_LOCK = threading.Lock()
_LLM_JOBS: dict[str, dict[str, Any]] = {}
_HAS_ALNUM_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]")
_TERMINAL_PUNCT_ONLY_RE = re.compile(r"^[.!?…,:;]+$")


class _ExportCancelled(Exception):
    """Сигнальное исключение мгновенной отмены задачи экспорта пользователем."""


@dataclass
class _ExportJobControl:
    """Потокобезопасное управление паузой, отменой и дочерним процессом ffmpeg для задачи экспорта."""

    pause_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    ffmpeg_proc: subprocess.Popen[str] | None = None

    def __post_init__(self) -> None:
        self.pause_event.set()


def _export_log(job_id: str, msg: str, level: int = logging.INFO, *, to_file: bool = True) -> None:
    """Пишет событие экспорта в data/logs/export.log (если to_file=True) и добавляет строку в кольцевой хвост UI."""
    if to_file:
        _EXPORT_LOGGER.log(level, "%s", msg)
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
        if job is not None:
            tail = list(job.get("log_tail") or [])
            tail.append(line)
            if len(tail) > 14:
                tail = tail[-14:]
            job["log_tail"] = tail


def _fmt_duration_human(seconds: float) -> str:
    """Форматирует длительность в секундах в компактную строку («12 с» / «3 мин 15 с» / «1 ч 05 мин»)."""
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec} с"
    mins, rem_s = divmod(sec, 60)
    if mins < 60:
        return f"{mins} мин {rem_s:02d} с"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs} ч {rem_m:02d} мин"


def _check_export_pause_cancel(job_id: str, ctrl: _ExportJobControl) -> float:
    """Проверяет отмену и паузу; возвращает количество секунд, проведённых на паузе."""
    if ctrl.cancel_event.is_set():
        raise _ExportCancelled()
    if ctrl.pause_event.is_set():
        return 0.0

    pause_started = time.perf_counter()
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
        if job is not None and job.get("status") not in ("cancelled", "cancelling", "done", "error"):
            job["status"] = "paused"
            job["status_detail"] = "На паузе"
    _export_log(job_id, "Экспорт поставлен на паузу.")

    while not ctrl.pause_event.is_set():
        if ctrl.cancel_event.is_set():
            raise _ExportCancelled()
        ctrl.pause_event.wait(timeout=0.25)

    if ctrl.cancel_event.is_set():
        raise _ExportCancelled()

    paused_dur = time.perf_counter() - pause_started
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
        if job is not None and job.get("status") == "paused":
            job["status"] = "running"
            job["status_detail"] = "Возобновление..."
    _export_log(job_id, f"Экспорт продолжен (пауза {paused_dur:.1f} с).")
    return paused_dur


# ==============================================================================
# Pydantic-модели запросов API
# ==============================================================================


class DSPPayload(BaseModel):
    """Параметры эквалайзера и эффектов тембра."""

    enabled: bool = False
    highpass_hz: int = 80
    low_db: float = 0.0
    mid_db: float = 0.0
    presence_db: float = 0.0
    air_db: float = 0.0
    compression: int = 0
    pitch_semitones: float = 0.0
    robot_amount: int = 0

    def to_config(self) -> VoiceDSPConfig:
        """Конвертирует параметры запроса в конфигурацию DSP-модуля."""
        return VoiceDSPConfig(
            enabled=self.enabled,
            highpass_hz=int(self.highpass_hz),
            low_db=float(self.low_db),
            mid_db=float(self.mid_db),
            presence_db=float(self.presence_db),
            air_db=float(self.air_db),
            compression=int(self.compression),
            pitch_semitones=float(self.pitch_semitones),
            robot_amount=int(self.robot_amount),
        )


class DramaSegmentPayload(BaseModel):
    """Один голосовой фрагмент (реплика или слова автора) для многоголосого синтеза."""

    text: str
    speaker: str = "ru_ekaterina"
    silero_rate: str = "medium"
    # Эмоциональная подача сегмента: neutral | whisper | angry | sad | excited | thought.
    emotion: str = "neutral"


class LlmDirectorConfigRequest(BaseModel):
    """Параметры подключения к OpenAI-совместимому серверу LLM (портативный llama-server / Ollama / BYOK)."""

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "Qwen3-8B-Q4_K_M.gguf"
    api_key: str = ""
    temperature: float = 0.15
    batch_size: int = 18
    timeout_sec: int = 120
    skip_neutral_prose: bool = True
    auto_manage_local: bool = True

    def to_config(self) -> LlmDirectorConfig:
        """Конвертирует Pydantic-модель в нормализованный датакласс LlmDirectorConfig."""
        return LlmDirectorConfig(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            temperature=self.temperature,
            batch_size=self.batch_size,
            timeout_sec=self.timeout_sec,
            skip_neutral_prose=self.skip_neutral_prose,
            auto_manage_local=self.auto_manage_local,
        ).normalized()


class LlmAnnotateRequest(BaseModel):
    """Запрос на фоновую разметку ролей и эмоций главы или всей книги через LLM-режиссёра."""

    chapter_index: int | None = None
    config: LlmDirectorConfigRequest | None = None


class SpeakRequest(BaseModel):
    """Запрос на озвучку одного абзаца в реальном времени (одним голосом или по ролям)."""

    text: str
    speaker: str = "ru_ekaterina"
    silero_rate: str = "medium"
    silero_pitch: str = "medium"
    sample_rate: int = 48000
    auto_stress: bool = True
    convert_numbers: bool = True
    period_pause_ms: int = 460
    comma_pause_ms: int = 200
    dash_pause_ms: int = 320
    exclamation_pause_ms: int = 480
    semicolon_pause_ms: int = 280
    intonation_excl_amount: int = 65
    intonation_quest_amount: int = 65
    narrative_contour_st: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
    dsp: DSPPayload | None = None
    # Если передан список сегментов — синтезируем абзац многоголосо по ролям.
    drama_segments: list[DramaSegmentPayload] | None = None
    speaker_switch_pause_ms: int = 140
    # Семантический тип текстового блока FB2 (prose | title | epigraph | poem | cite) и конец строфы.
    block_type: str = "prose"
    stanza_end: bool = False


class ProgressUpdateRequest(BaseModel):
    """Сохранение текущей позиции чтения, закладок и индивидуального голоса книги."""

    current_paragraph: int = 0
    bookmarks: list[int] | None = None
    voice_speaker: str | None = None
    voice_rate: str | None = None


class ExportBookRequest(BaseModel):
    """Параметры экспорта одной главы или всей книги в WAV-аудиокнигу."""

    chapter_index: int | None = None
    speaker: str = "ru_ekaterina"
    silero_rate: str = "medium"
    silero_pitch: str = "medium"
    sample_rate: int = 48000
    paragraph_pause_ms: int = 750
    period_pause_ms: int = 460
    comma_pause_ms: int = 200
    dash_pause_ms: int = 320
    exclamation_pause_ms: int = 480
    semicolon_pause_ms: int = 280
    intonation_excl_amount: int = 65
    intonation_quest_amount: int = 65
    narrative_contour_st: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
    auto_stress: bool = True
    convert_numbers: bool = True
    use_drama: bool = False
    # Формат экспорта аудиокниги: "m4b" (единый файл с главами и обложкой) или "wav" (по главам).
    export_format: str = "m4b"
    # Профиль синтеза: "fast" (Silero/ONNX), "hybrid" (эмоциональные реплики через CosyVoice3), "studio" (вся книга CosyVoice3).
    quality_profile: str = "fast"
    # Режим 2-ступенчатой ASR-проверки для студийного TTS: "off" | "fast" (эвристика + GigaAM) | "strict" (GigaAM на всё).
    asr_verify_mode: str = "fast"
    dsp: DSPPayload | None = None


class OnnxInstallRequest(BaseModel):
    """Запрос на скачивание лицензионно проверенного CC0 ONNX-голоса из каталога."""

    voice_id: str


class DictionaryRequest(BaseModel):
    """Обновление словаря произношения."""

    entries: dict[str, str]


class PersonalSurnameItem(BaseModel):
    """Одна запись персонального словаря фамилий пользователя (data/user_surnames.tsv)."""

    lemma: str
    stress_pos: int = -1
    yo_pos: int = -1
    declension: str = "ov"
    case_mode: str = "any"
    eh_positions: list[int] = []


class PersonalSurnamesRequest(BaseModel):
    """Запрос на сохранение всего персонального списка фамилий."""

    entries: list[PersonalSurnameItem]


class PreviewSurnamesRequest(BaseModel):
    """Запрос на пакетный предпросмотр актуальных ударений для найденных в книге имён."""

    words: list[str]


class SettingsRequest(BaseModel):
    """Сохранение настроек читалки и эквалайзера."""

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
    narrative_contour_st: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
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


# ==============================================================================
# Вспомогательные функции библиотеки книг и лёгкого хранилища прогресса
# ==============================================================================

_LIBRARY_LOCK = threading.RLock()
_LIBRARY_CACHE: list[dict[str, Any]] | None = None
_LIBRARY_CACHE_STAT: tuple[int, int] | None = None
_PROGRESS_CACHE: dict[str, dict[str, Any]] | None = None
_PROGRESS_CACHE_STAT: tuple[int, int] | None = None


def _file_stat_sig(path: Path) -> tuple[int, int] | None:
    """Возвращает пару (mtime_ns, size) файла для валидации кэша в памяти."""
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _load_progress_map() -> dict[str, dict[str, Any]]:
    """Считывает лёгкий индекс прогресса чтения (progress.json) с кэшем по (mtime_ns, size)."""
    global _PROGRESS_CACHE, _PROGRESS_CACHE_STAT
    with _LIBRARY_LOCK:
        ensure_directories()
        sig = _file_stat_sig(PROGRESS_PATH)
        if sig is None:
            _PROGRESS_CACHE = {}
            _PROGRESS_CACHE_STAT = None
            return {}
        if _PROGRESS_CACHE is not None and _PROGRESS_CACHE_STAT == sig:
            return {k: dict(v) for k, v in _PROGRESS_CACHE.items()}
        try:
            raw = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
            data = raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            data = {}
        _PROGRESS_CACHE = {
            str(k): dict(v) for k, v in data.items() if isinstance(v, dict)
        }
        _PROGRESS_CACHE_STAT = sig
        return {k: dict(v) for k, v in _PROGRESS_CACHE.items()}


def _save_progress_map(data: dict[str, dict[str, Any]]) -> None:
    """Атомарно сохраняет лёгкий индекс прогресса чтения в progress.json и обновляет кэш."""
    global _PROGRESS_CACHE, _PROGRESS_CACHE_STAT
    with _LIBRARY_LOCK:
        ensure_directories()
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        tmp_path = PROGRESS_PATH.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(PROGRESS_PATH)
        _PROGRESS_CACHE = {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
        _PROGRESS_CACHE_STAT = _file_stat_sig(PROGRESS_PATH)


def _load_library_raw() -> list[dict[str, Any]]:
    """Считывает базовый индекс книг (library.json) с кэшированием в памяти по (mtime_ns, size)."""
    global _LIBRARY_CACHE, _LIBRARY_CACHE_STAT
    with _LIBRARY_LOCK:
        ensure_directories()
        sig = _file_stat_sig(LIBRARY_PATH)
        if sig is None:
            _LIBRARY_CACHE = []
            _LIBRARY_CACHE_STAT = None
            return []
        if _LIBRARY_CACHE is not None and _LIBRARY_CACHE_STAT == sig:
            return [dict(item) for item in _LIBRARY_CACHE]
        try:
            items = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
            parsed = items if isinstance(items, list) else []
        except (OSError, json.JSONDecodeError):
            parsed = []
        _LIBRARY_CACHE = [dict(item) for item in parsed if isinstance(item, dict)]
        _LIBRARY_CACHE_STAT = sig
        return [dict(item) for item in _LIBRARY_CACHE]


def _load_library() -> list[dict[str, Any]]:
    """Возвращает индекс книг с прозрачно подмешанными актуальными позициями из progress.json."""
    with _LIBRARY_LOCK:
        items = _load_library_raw()
        progress_map = _load_progress_map()
        for item in items:
            p = progress_map.get(str(item.get("id", "")))
            if not p:
                continue
            if "current_paragraph" in p and p["current_paragraph"] is not None:
                item["current_paragraph"] = max(0, int(p["current_paragraph"]))
            if "bookmarks" in p and p["bookmarks"] is not None:
                item["bookmarks"] = list(p["bookmarks"])
            if "voice_speaker" in p and p["voice_speaker"] is not None:
                item["voice_speaker"] = p["voice_speaker"]
            if "voice_rate" in p and p["voice_rate"] is not None:
                item["voice_rate"] = p["voice_rate"]
        return items


def _save_library(items: list[dict[str, Any]]) -> None:
    """Атомарно сохраняет индекс библиотеки книг (компактный JSON) и обновляет кэш в памяти."""
    global _LIBRARY_CACHE, _LIBRARY_CACHE_STAT
    with _LIBRARY_LOCK:
        ensure_directories()
        payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        tmp_path = LIBRARY_PATH.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(LIBRARY_PATH)
        _LIBRARY_CACHE = [dict(item) for item in items if isinstance(item, dict)]
        _LIBRARY_CACHE_STAT = _file_stat_sig(LIBRARY_PATH)


def _load_parsed_book(book_id: str) -> dict[str, Any]:
    """Загружает разобранную структуру книги (главы и абзацы) по её ID."""
    book_file = PARSED_BOOKS_DIR / f"{book_id}.json"
    if not book_file.is_file():
        raise HTTPException(status_code=404, detail="Книга не найдена в библиотеке.")
    return json.loads(book_file.read_text(encoding="utf-8"))


def _drama_script_path(book_id: str) -> Path:
    """Возвращает безопасный путь к JSON-файлу сценария аудиоспектакля для книги."""
    safe_id = re.sub(r"[^A-Za-z0-9_\-]", "", str(book_id).strip())
    if not safe_id:
        raise HTTPException(status_code=400, detail="Некорректный идентификатор книги.")
    ensure_directories()
    return DRAMA_SCRIPTS_DIR / f"{safe_id}.json"


def _load_drama_script(book_id: str) -> dict[str, Any] | None:
    """Считывает сохранённый сценарий аудиоспектакля книги или возвращает None."""
    path = _drama_script_path(book_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _resolve_drama_segments_for_paragraph(
    p_idx: int,
    p_text: str,
    script: dict[str, Any],
) -> list[DramaSegmentPayload]:
    """Разворачивает сохранённую разметку абзаца из сценария в список голосовых сегментов."""
    narrator_speaker = str(script.get("narrator_speaker") or "ru_ekaterina")
    narrator_rate = str(script.get("narrator_rate") or "medium")
    char_map: dict[str, dict[str, Any]] = {}
    for ch in script.get("characters", []) or []:
        if isinstance(ch, dict) and ch.get("id"):
            char_map[str(ch["id"])] = ch

    assignments = script.get("assignments") or {}
    raw_segs = assignments.get(str(p_idx))
    if not isinstance(raw_segs, list) or not raw_segs:
        clean = p_text.strip()
        if not clean:
            return []
        return [DramaSegmentPayload(text=clean, speaker=narrator_speaker, silero_rate=narrator_rate)]

    merged: list[DramaSegmentPayload] = []
    for seg in raw_segs:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        # Игнорируем изолированные пунктуационные хвосты (например, «.» после кавычек прямой речи),
        # при необходимости аккуратно приклеивая знак препинания к предыдущему сегменту.
        if not _HAS_ALNUM_RE.search(txt):
            if merged and _TERMINAL_PUNCT_ONLY_RE.match(txt) and merged[-1].text[-1] not in ".!?…,:;":
                merged[-1].text = f"{merged[-1].text}{txt[0]}"
            continue
        cid = str(seg.get("character_id") or "narrator")
        if cid == "narrator" or cid not in char_map:
            spk = narrator_speaker
            rate = narrator_rate
        else:
            ch = char_map[cid]
            spk = str(ch.get("speaker") or narrator_speaker)
            rate = str(ch.get("silero_rate") or narrator_rate)

        emo = str(seg.get("emotion") or "neutral").strip().lower()
        if merged and merged[-1].speaker == spk and merged[-1].silero_rate == rate and merged[-1].emotion == emo:
            merged[-1].text = f"{merged[-1].text} {txt}"
        else:
            merged.append(DramaSegmentPayload(text=txt, speaker=spk, silero_rate=rate, emotion=emo))
    return merged


def _synthesize_raw_routed(
    *,
    text: str,
    speaker: str,
    silero_rate: str,
    silero_pitch: str,
    requested_sr: int,
    period_pause_ms: int,
    comma_pause_ms: int,
    dash_pause_ms: int,
    exclamation_pause_ms: int,
    semicolon_pause_ms: int,
    intonation_excl_amount: int,
    intonation_quest_amount: int,
    narrative_contour_st: list[float] | None = None,
    emotion: str = "neutral",
) -> tuple[np.ndarray, int, float]:
    """Маршрутизирует синтез между Silero v5, ONNX VITS ('onnx:') и студийным CosyVoice3 ('studio:')."""
    spk = speaker or ""
    if spk.startswith("studio:"):
        return studio_engine.synthesize_raw(
            text=text,
            speaker=spk,
            emotion=emotion,
            silero_rate=silero_rate,
        )
    if spk.startswith("onnx:"):
        return onnx_engine.synthesize_raw(
            text=text,
            speaker=spk,
            silero_rate=silero_rate,
            requested_sr=requested_sr,
            period_pause_ms=period_pause_ms,
            comma_pause_ms=comma_pause_ms,
            dash_pause_ms=dash_pause_ms,
            exclamation_pause_ms=exclamation_pause_ms,
            semicolon_pause_ms=semicolon_pause_ms,
            intonation_excl_amount=intonation_excl_amount,
            intonation_quest_amount=intonation_quest_amount,
            narrative_contour_st=narrative_contour_st,
        )
    return engine.synthesize_raw(
        text=text,
        speaker=spk,
        silero_rate=silero_rate,
        silero_pitch=silero_pitch,
        requested_sr=requested_sr,
        period_pause_ms=period_pause_ms,
        comma_pause_ms=comma_pause_ms,
        dash_pause_ms=dash_pause_ms,
        exclamation_pause_ms=exclamation_pause_ms,
        semicolon_pause_ms=semicolon_pause_ms,
        intonation_excl_amount=intonation_excl_amount,
        intonation_quest_amount=intonation_quest_amount,
        narrative_contour_st=narrative_contour_st,
    )


def _synthesize_drama_segments(
    segments: list[DramaSegmentPayload],
    *,
    dictionary: dict[str, str],
    convert_numbers: bool,
    auto_stress: bool,
    silero_pitch: str,
    sample_rate: int,
    period_pause_ms: int,
    comma_pause_ms: int,
    dash_pause_ms: int,
    exclamation_pause_ms: int,
    semicolon_pause_ms: int,
    intonation_excl_amount: int,
    intonation_quest_amount: int,
    speaker_switch_pause_ms: int,
    narrative_contour_st: list[float] | None = None,
    quality_profile: str = "fast",
    asr_verify_mode: str = "fast",
    asr_stats: dict[str, int] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    pause_wait: Callable[[], None] | None = None,
    job_id: str | None = None,
) -> tuple[np.ndarray, int, bool, str | None]:
    """Синтезирует абзац по голосовым сегментам с эмоциями, студийным роутингом и ASR-контролем."""
    wav_parts: list[np.ndarray] = []
    actual_sr = sample_rate
    pause_ms = max(0, min(600, int(speaker_switch_pause_ms)))
    active_emotions: list[str] = []
    q_prof = (quality_profile or "fast").strip().lower()

    for seg in segments:
        if pause_wait is not None:
            pause_wait()
        if cancel_check is not None and cancel_check():
            raise _ExportCancelled()

        norm = normalize_book_text(
            seg.text,
            dictionary=dictionary,
            convert_numbers=convert_numbers,
            apply_stress=auto_stress,
        )
        if not norm:
            continue

        emo = (seg.emotion or "neutral").strip().lower()
        is_studio_spk = (seg.speaker or "").startswith("studio:")
        # В гибридном режиме короткие нейтральные авторские ремарки (<= 24 симв., «сказал он.»)
        # озвучиваем мгновенно на Silero/ONNX без лишней прогонки через CosyVoice 3.0.
        is_short_neutral_remark = (emo == "neutral" and len(norm) <= 24)
        use_studio = (
            is_studio_spk
            or q_prof == "studio"
            or (q_prof == "hybrid" and ((emo != "neutral") or (len(segments) > 1 and not is_short_neutral_remark)))
        ) and studio_engine.is_installed()

        used_cosyvoice = False
        if use_studio:
            def _fb_fn(fb_text: str, fb_spk: str) -> tuple[np.ndarray, int]:
                fb_w, fb_sr, _ = _synthesize_raw_routed(
                    text=fb_text,
                    speaker=fb_spk,
                    silero_rate=seg.silero_rate,
                    silero_pitch=silero_pitch,
                    requested_sr=sample_rate,
                    period_pause_ms=period_pause_ms,
                    comma_pause_ms=comma_pause_ms,
                    dash_pause_ms=dash_pause_ms,
                    exclamation_pause_ms=exclamation_pause_ms,
                    semicolon_pause_ms=semicolon_pause_ms,
                    intonation_excl_amount=intonation_excl_amount,
                    intonation_quest_amount=intonation_quest_amount,
                    narrative_contour_st=narrative_contour_st,
                )
                return fb_w, fb_sr

            seg_wav, seg_sr, meta = studio_engine.synthesize_verified(
                text=norm,
                speaker=seg.speaker,
                emotion=emo,
                silero_rate=seg.silero_rate,
                asr_mode=asr_verify_mode,
                fallback_synth_fn=_fb_fn,
                cancel_check=cancel_check,
                pause_wait=pause_wait,
            )
            if meta.get("engine") == "cancelled" or (cancel_check is not None and cancel_check()):
                raise _ExportCancelled()
            used_cosyvoice = meta.get("engine") == "cosyvoice3"
            if asr_stats is not None:
                asr_stats["studio_segments"] = asr_stats.get("studio_segments", 0) + 1
                retries = max(0, int(meta.get("attempts", 1)) - 1)
                asr_stats["retries"] = asr_stats.get("retries", 0) + retries
                if meta.get("fallback_used"):
                    asr_stats["fallbacks"] = asr_stats.get("fallbacks", 0) + 1
                if job_id and (retries > 0 or meta.get("fallback_used") or float(meta.get("elapsed_sec") or 0.0) >= 3.5):
                    _export_log(
                        job_id,
                        f"Сегмент CosyVoice3 ({seg.speaker}, {emo}, {len(norm)} симв.): "
                        f"{meta.get('elapsed_sec', '?')} с, попыток={meta.get('attempts')}, "
                        f"фолбэк={bool(meta.get('fallback_used'))}"
                        + (f", причина={meta.get('reason')}" if meta.get("reason") else ""),
                    )
        else:
            seg_wav, seg_sr, _ = _synthesize_raw_routed(
                text=norm,
                speaker=seg.speaker,
                silero_rate=seg.silero_rate,
                silero_pitch=silero_pitch,
                requested_sr=sample_rate,
                period_pause_ms=period_pause_ms,
                comma_pause_ms=comma_pause_ms,
                dash_pause_ms=dash_pause_ms,
                exclamation_pause_ms=exclamation_pause_ms,
                semicolon_pause_ms=semicolon_pause_ms,
                intonation_excl_amount=intonation_excl_amount,
                intonation_quest_amount=intonation_quest_amount,
                narrative_contour_st=narrative_contour_st,
                emotion=emo,
            )
        if seg_wav.size == 0:
            continue

        # Для CosyVoice3 эмоция уже сгенерирована нейросетью (для 'thought' добавляем лёгкий камерный реверб);
        # для Silero/ONNX (включая авто-фолбэк) применяем полный акустический DSP-профиль эмоции.
        if emo != "neutral":
            if not used_cosyvoice or emo == "thought":
                seg_wav = apply_emotion_style(seg_wav, seg_sr, emo)
            active_emotions.append(emo)

        # Выравниваем каждый сегмент с учётом динамического смещения эмоции (шёпот/крик/мысли).
        if len(segments) > 1 or emo != "neutral":
            seg_lufs = get_emotion_target_lufs(emo, -18.0)
            seg_wav = normalize_lufs(seg_wav, seg_sr, target_lufs=seg_lufs, true_peak_dbfs=-1.0)

        if wav_parts and pause_ms > 0:
            gap_samples = int(seg_sr * pause_ms / 1000.0)
            if gap_samples > 0:
                wav_parts.append(np.zeros(gap_samples, dtype=np.float32))
        wav_parts.append(seg_wav.astype(np.float32, copy=False))
        actual_sr = seg_sr

    if not wav_parts:
        return np.zeros(0, dtype=np.float32), actual_sr, False, None
    has_emo = len(active_emotions) > 0
    single_emo = active_emotions[0] if (len(segments) == 1 and len(active_emotions) == 1) else None
    if len(wav_parts) == 1:
        return wav_parts[0], actual_sr, has_emo, single_emo
    return np.concatenate(wav_parts), actual_sr, has_emo, single_emo


# ==============================================================================
# Эндпоинты конфигурации и состояния
# ==============================================================================


@app.get("/api/bootstrap")
def api_bootstrap() -> dict[str, Any]:
    """Возвращает стартовое состояние: движок, голоса, пресеты EQ, настройки, словарь, фамилии и библиотеку."""
    return {
        "engine": engine.get_status(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
        "onnx_voices": onnx_engine.get_catalog_status(),
        "studio_voices": studio_engine.list_studio_voices(),
        "studio_status": studio_engine.get_status(),
        "eq_presets": EQ_PRESETS,
        "settings": load_settings().__dict__,
        "dictionary": load_dictionary(),
        "personal_surnames": [e.to_dict() for e in shared_surnames.list_user_entries()],
        "voice_styles": list_voice_styles(),
        "library": _load_library(),
        "m4b_supported": bool(find_ffmpeg_executable()),
    }


@app.get("/api/studio-voices")
def api_list_studio_voices() -> dict[str, Any]:
    """Возвращает статус студийного TTS (CosyVoice 3.0 + GigaAM-v3-CTC) и список живых эталонов."""
    return {
        "status": studio_engine.get_status(),
        "items": studio_engine.list_studio_voices(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.post("/api/studio-voices/upload")
async def api_upload_studio_voice(
    file: UploadFile = File(...),
    name: str = Form(""),
    gender: str = Form("female"),
    prompt_text: str = Form(""),
) -> dict[str, Any]:
    """Загружает 5–15 сек эталон голоса для CosyVoice 3.0 с авто-транскрипцией через GigaAM-v3-CTC."""
    raw = await file.read()
    try:
        item = studio_engine.save_studio_voice(
            name=name,
            gender=gender,
            audio_bytes=raw,
            filename=file.filename or "voice.wav",
            prompt_text=prompt_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _STUDIO_LOGGER.exception("Ошибка сохранения эталона студийного голоса '%s'", file.filename)
        raise HTTPException(status_code=500, detail=f"Не удалось сохранить эталон голоса: {exc}") from exc
    return {
        "ok": True,
        "item": item,
        "items": studio_engine.list_studio_voices(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.delete("/api/studio-voices/{voice_id}")
def api_delete_studio_voice(voice_id: str) -> dict[str, Any]:
    """Удаляет пользовательский студийный эталон голоса."""
    studio_engine.delete_studio_voice(voice_id)
    return {
        "ok": True,
        "items": studio_engine.list_studio_voices(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.post("/api/studio-tts/unload")
def api_unload_studio_tts() -> dict[str, Any]:
    """Освобождает VRAM от студийного CosyVoice 3.0 и RAM от ASR-модели GigaAM-v3-CTC."""
    studio_engine.unload()
    shared_asr_verifier.unload()
    return {"ok": True, "status": studio_engine.get_status()}


@app.get("/api/onnx-voices")
def api_list_onnx_voices() -> dict[str, Any]:
    """Возвращает каталог лицензионно проверенных CC0 и пользовательских ONNX-голосов."""
    return {
        "items": onnx_engine.get_catalog_status(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.post("/api/onnx-voices/install")
def api_install_onnx_voice(req: OnnxInstallRequest) -> dict[str, Any]:
    """Скачивает CC0 ONNX-голос из официального каталога и добавляет его в список дикторов."""
    try:
        meta = onnx_engine.install_catalog_voice(req.voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _ONNX_LOGGER.exception("Ошибка установки ONNX-голоса '%s'", req.voice_id)
        raise HTTPException(status_code=500, detail=f"Не удалось скачать ONNX-голос: {exc}") from exc
    return {
        "ok": True,
        "installed": meta,
        "items": onnx_engine.get_catalog_status(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.post("/api/onnx-voices/import")
async def api_import_onnx_voice(
    onnx_file: UploadFile = File(...),
    config_file: UploadFile = File(...),
    name: str = Form("Свой ONNX-голос"),
    gender: str = Form("male"),
) -> dict[str, Any]:
    """Импортирует локальную пару .onnx + .onnx.json пользовательского VITS-голоса."""
    onnx_bytes = await onnx_file.read()
    config_bytes = await config_file.read()
    try:
        meta = onnx_engine.import_custom_voice(
            onnx_bytes=onnx_bytes,
            config_bytes=config_bytes,
            name=name,
            gender=gender,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _ONNX_LOGGER.exception("Ошибка импорта пользовательского ONNX-голоса '%s'", name)
        raise HTTPException(status_code=500, detail=f"Ошибка импорта ONNX-голоса: {exc}") from exc
    return {
        "ok": True,
        "installed": meta,
        "items": onnx_engine.get_catalog_status(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.delete("/api/onnx-voices/{voice_id}")
def api_delete_onnx_voice(voice_id: str) -> dict[str, Any]:
    """Удаляет установленный ONNX-голос с диска и обновляет список дикторов."""
    onnx_engine.delete_voice(voice_id)
    return {
        "ok": True,
        "items": onnx_engine.get_catalog_status(),
        "speakers": SILERO_SPEAKERS + onnx_engine.list_speaker_options() + studio_engine.list_speaker_options(),
    }


@app.get("/api/voice-styles")
def api_list_voice_styles() -> dict[str, Any]:
    """Возвращает сохранённые профили манеры чтения дикторов."""
    items = list_voice_styles()
    return {"items": items, "count": len(items)}


@app.post("/api/voice-styles/analyze")
async def api_analyze_voice_style(
    file: UploadFile = File(...),
    name: str = Form(""),
) -> dict[str, Any]:
    """Анализирует аудиозапись диктора (паузы, темп, F0-контур, EQ) и сохраняет профиль."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Аудиофайл не выбран.")
    raw = await file.read()
    if len(raw) > 80 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Файл слишком большой (максимум 80 МБ).")
    try:
        profile = analyze_voice_sample(raw, file.filename, style_name=name)
        save_voice_style(profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _LIB_LOGGER.exception("Ошибка анализа голосового стиля '%s'", file.filename)
        raise HTTPException(status_code=500, detail=f"Ошибка анализа аудиозаписи: {exc}") from exc
    return {"ok": True, "profile": profile, "items": list_voice_styles()}


@app.delete("/api/voice-styles/{style_id}")
def api_delete_voice_style(style_id: str) -> dict[str, Any]:
    """Удаляет сохранённый профиль манеры диктора."""
    delete_voice_style(style_id)
    return {"ok": True, "items": list_voice_styles()}


@app.put("/api/settings")
def api_save_settings(req: SettingsRequest) -> dict[str, Any]:
    """Сохраняет настройки голоса, эквалайзера и отображения текста."""
    cfg = ReaderSettings(**req.model_dump())
    save_settings(cfg)
    return {"ok": True, "settings": cfg.__dict__}


@app.put("/api/dictionary")
def api_save_dictionary(req: DictionaryRequest) -> dict[str, Any]:
    """Сохраняет пользовательский словарь произношения аббревиатур и имён."""
    saved = save_dictionary(req.entries)
    return {"ok": True, "dictionary": saved}


@app.get("/api/surnames")
def api_get_personal_surnames() -> dict[str, Any]:
    """Возвращает персональный список фамилий из локального файла data/user_surnames.tsv."""
    items = shared_surnames.list_user_entries()
    return {
        "entries": [e.to_dict() for e in items],
        "count": len(items),
    }


@app.put("/api/surnames")
def api_save_personal_surnames(req: PersonalSurnamesRequest) -> dict[str, Any]:
    """Сохраняет персональный список фамилий в data/user_surnames.tsv без изменения базового словаря."""
    try:
        saved = shared_surnames.save_user_entries([item.model_dump() for item in req.entries])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Сбрасываем кэш синтезаторов, чтобы изменённые ударения сразу применялись при воспроизведении.
    engine.clear_cache()
    onnx_engine.clear_cache()
    return {
        "ok": True,
        "entries": [e.to_dict() for e in saved],
        "count": len(saved),
    }


@app.post("/api/surnames/preview-batch")
def api_preview_surnames_batch(req: PreviewSurnamesRequest) -> dict[str, Any]:
    """Возвращает текущее ударение Silero и наличие в базовом/персональном слое для списка слов."""
    results: dict[str, dict[str, Any]] = {}
    unique_words: list[str] = []
    seen: set[str] = set()
    for raw in req.words[:250]:
        clean = str(raw).strip().lower()
        if clean and clean not in seen:
            seen.add(clean)
            unique_words.append(clean)

    for word in unique_words:
        cap_word = word[0].upper() + word[1:]
        hit = shared_surnames.lookup_with_source(word)
        in_personal = bool(hit and hit[3] == "user")
        in_base = bool(hit and hit[3] == "base")
        if hit is not None:
            silero_form = hit[0]
        else:
            # Спрашиваем актуальный пайплайн расстановки ударений (silero-stress + словарь).
            stressed = apply_russian_stress(f"сказал {cap_word}", use_shared_dict=True)
            parts = stressed.strip().split()
            silero_form = parts[-1] if parts else word

        results[word] = {
            "silero": silero_form,
            "in_base": in_base,
            "in_personal": in_personal,
        }

    return {"items": results}


# ==============================================================================
# Эндпоинты библиотеки книг FB2 / FB2.ZIP / TXT
# ==============================================================================


@app.post("/api/books/upload")
async def api_upload_book(file: UploadFile = File(...)) -> dict[str, Any]:
    """Принимает файл книги (.fb2, .fb2.zip, .txt), разбирает на главы и добавляет в библиотеку."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Файл книги не выбран.")

    raw = await file.read()
    try:
        parsed = parse_book_bytes(raw, file.filename)
    except Exception as exc:
        _LIB_LOGGER.exception("Ошибка разбора загружаемой книги '%s'", file.filename)
        raise HTTPException(status_code=400, detail=f"Ошибка разбора книги: {exc}") from exc

    # Сохраняем исходник в папку books/ и разобранный JSON в data/parsed_books/.
    safe_source = f"{parsed.id}_{Path(file.filename).name}"
    (BOOKS_DIR / safe_source).write_bytes(raw)
    (PARSED_BOOKS_DIR / f"{parsed.id}.json").write_text(
        json.dumps(parsed.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )

    library = _load_library()
    existing = next((b for b in library if b["id"] == parsed.id), None)
    entry = {
        "id": parsed.id,
        "title": parsed.title,
        "author": parsed.author,
        "annotation": parsed.annotation,
        "cover_data_url": parsed.cover_data_url,
        "chapter_count": len(parsed.chapters),
        "paragraph_count": len(parsed.paragraphs),
        "current_paragraph": existing["current_paragraph"] if existing else 0,
        "bookmarks": existing.get("bookmarks", []) if existing else [],
        "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    library = [entry] + [b for b in library if b["id"] != parsed.id]
    _save_library(library)

    return {"ok": True, "book": entry, "library": library}


@app.get("/api/books/{book_id}")
def api_get_book(book_id: str) -> dict[str, Any]:
    """Возвращает полный текст книги, оглавление и текущую позицию чтения."""
    book = _load_parsed_book(book_id)
    library = _load_library()
    meta = next((b for b in library if b["id"] == book_id), None)
    book["current_paragraph"] = meta["current_paragraph"] if meta else 0
    book["bookmarks"] = meta.get("bookmarks", []) if meta else []
    book["voice_speaker"] = meta.get("voice_speaker") if meta else None
    book["voice_rate"] = meta.get("voice_rate") if meta else None
    return book


@app.put("/api/books/{book_id}/progress")
def api_save_progress(book_id: str, req: ProgressUpdateRequest) -> dict[str, Any]:
    """Быстро сохраняет позицию чтения, закладки и голос книги в отдельный лёгкий progress.json."""
    with _LIBRARY_LOCK:
        progress_map = _load_progress_map()
        prev = dict(progress_map.get(book_id) or {})
        # При первой миграции записи из library.json сохраняем ранее выбранные закладки и голос.
        if not prev:
            base = next((b for b in _load_library_raw() if b.get("id") == book_id), None)
            if base is not None:
                if base.get("bookmarks") is not None:
                    prev["bookmarks"] = list(base["bookmarks"])
                if base.get("voice_speaker") is not None:
                    prev["voice_speaker"] = base["voice_speaker"]
                if base.get("voice_rate") is not None:
                    prev["voice_rate"] = base["voice_rate"]

        prev["current_paragraph"] = max(0, int(req.current_paragraph))
        if req.bookmarks is not None:
            prev["bookmarks"] = sorted(set(int(x) for x in req.bookmarks if int(x) >= 0))
        if req.voice_speaker is not None:
            prev["voice_speaker"] = req.voice_speaker
        if req.voice_rate is not None:
            prev["voice_rate"] = req.voice_rate

        progress_map[book_id] = prev
        _save_progress_map(progress_map)
    return {"ok": True}


@app.delete("/api/books/{book_id}")
def api_delete_book(book_id: str) -> dict[str, Any]:
    """Удаляет книгу из библиотеки, её прогресс, разобранный кэш и сценарий спектакля."""
    with _LIBRARY_LOCK:
        library = [b for b in _load_library_raw() if b["id"] != book_id]
        _save_library(library)
        progress_map = _load_progress_map()
        if book_id in progress_map:
            progress_map.pop(book_id, None)
            _save_progress_map(progress_map)
        library = _load_library()
    parsed_file = PARSED_BOOKS_DIR / f"{book_id}.json"
    if parsed_file.exists():
        parsed_file.unlink()
    drama_file = DRAMA_SCRIPTS_DIR / f"{re.sub(r'[^A-Za-z0-9_\\-]', '', str(book_id).strip())}.json"
    if drama_file.is_file():
        drama_file.unlink(missing_ok=True)
    for src in BOOKS_DIR.glob(f"{book_id}_*"):
        src.unlink(missing_ok=True)
    return {"ok": True, "library": library}


# ==============================================================================
# Эндпоинты сценариев раздела «Аудиоспектакль» (хранение по book_id)
# ==============================================================================


@app.get("/api/books/{book_id}/drama")
def api_get_drama_script(book_id: str) -> dict[str, Any]:
    """Возвращает сохранённый сценарий аудиоспектакля для книги (или None)."""
    return {"script": _load_drama_script(book_id)}


@app.put("/api/books/{book_id}/drama")
def api_save_drama_script(book_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Атомарно сохраняет сценарий аудиоспектакля книги в data/drama_scripts/{book_id}.json."""
    path = _drama_script_path(book_id)
    payload["book_id"] = book_id
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return {"ok": True, "script": payload}


@app.delete("/api/books/{book_id}/drama")
def api_delete_drama_script(book_id: str) -> dict[str, Any]:
    """Удаляет сохранённый сценарий аудиоспектакля для книги."""
    path = _drama_script_path(book_id)
    if path.is_file():
        path.unlink(missing_ok=True)
    return {"ok": True}


# ==============================================================================
# Эндпоинты ИИ-режиссёра (LLM-разметка ролей и эмоций: llama.cpp / Ollama / BYOK)
# ==============================================================================


@app.get("/api/llm-director/config")
def api_get_llm_director_config() -> dict[str, Any]:
    """Возвращает сохранённые настройки подключения к LLM-режиссёру."""
    return {"config": load_llm_director_config().__dict__}


@app.put("/api/llm-director/config")
def api_save_llm_director_config(req: LlmDirectorConfigRequest) -> dict[str, Any]:
    """Сохраняет настройки подключения к OpenAI-совместимому серверу LLM."""
    saved = save_llm_director_config(req.to_config())
    return {"ok": True, "config": saved.__dict__}


@app.post("/api/llm-director/test")
def api_test_llm_director(req: LlmDirectorConfigRequest) -> dict[str, Any]:
    """Проверяет соединение с сервером LLM и возвращает список доступных моделей."""
    return test_llm_connection(req.to_config())


def _llm_annotate_worker(
    job_id: str,
    book_id: str,
    book: dict[str, Any],
    script: dict[str, Any],
    cfg: LlmDirectorConfig,
    chapter_index: int | None,
) -> None:
    """Фоновый воркер поэтапной LLM-разметки ролей и эмоций с сохранением сценария после каждого батча."""
    last_saved_script: dict[str, Any] | None = None

    def _save_script(sc: dict[str, Any]) -> None:
        nonlocal last_saved_script
        ensure_directories()
        path = _drama_script_path(book_id)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)
        last_saved_script = sc

    with log_context(f"llm={job_id[-10:]}"):
        _LLM_LOGGER.info(
            "Старт LLM-разметки: book=%s, chapter=%s, model=%s, base_url=%s",
            book_id,
            chapter_index,
            cfg.model,
            cfg.base_url,
        )
        try:
            def _progress(info: dict[str, Any]) -> None:
                with _LLM_LOCK:
                    if job_id in _LLM_JOBS:
                        _LLM_JOBS[job_id].update(info)

            updated_script, stats = annotate_drama_with_llm(
                book=book,
                script=script,
                cfg=cfg,
                chapter_index=chapter_index,
                on_progress=_progress,
                on_batch_saved=_save_script,
            )
            # Гарантированно сохраняем итоговый сценарий на диск (на случай 0 батчей или финальных правок).
            _save_script(updated_script)
            _LLM_LOGGER.info(
                "LLM-разметка завершена: batches=%s, candidates=%s, updated_segments=%s, skipped_prose=%s",
                stats.get("batches", 0),
                stats.get("candidates", 0),
                stats.get("updated_segments", 0),
                stats.get("skipped_prose", 0),
            )
            with _LLM_LOCK:
                _LLM_JOBS[job_id].update(
                    {
                        "status": "done",
                        "status_detail": "",
                        "stats": stats,
                        "script": updated_script,
                        "done_batches": stats.get("batches", 0),
                        "total_batches": stats.get("batches", 0),
                        "skipped_prose": stats.get("skipped_prose", 0),
                        "candidates": stats.get("candidates", 0),
                        "updated_segments": stats.get("updated_segments", 0),
                    }
                )
        except Exception as exc:
            _LLM_LOGGER.exception("Сбой LLM-разметки book=%s chapter=%s", book_id, chapter_index)
            with _LLM_LOCK:
                err_patch: dict[str, Any] = {
                    "status": "error",
                    "status_detail": "",
                    "error": str(exc),
                }
                if last_saved_script is not None:
                    err_patch["script"] = last_saved_script
                _LLM_JOBS[job_id].update(err_patch)


@app.post("/api/books/{book_id}/drama/llm-annotate")
def api_start_llm_annotate(book_id: str, req: LlmAnnotateRequest) -> dict[str, Any]:
    """Запускает фоновую LLM-разметку ролей и эмоций выбранной главы или всей книги."""
    book = _load_parsed_book(book_id)
    cfg = save_llm_director_config(req.config.to_config()) if req.config is not None else load_llm_director_config()

    script = _load_drama_script(book_id)
    if script is None:
        settings = load_settings()
        script = {
            "book_id": book_id,
            "enabled": True,
            "narrator_speaker": settings.speaker,
            "narrator_rate": settings.silero_rate,
            "speaker_switch_pause_ms": 140,
            "characters": [],
            "assignments": {},
            "updated_at": datetime.now().isoformat(),
        }

    job_id = f"llm_{book_id}_{int(datetime.now().timestamp() * 1000)}"
    with _LLM_LOCK:
        _LLM_JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "status_detail": "",
            "done_batches": 0,
            "total_batches": 1,
            "skipped_prose": 0,
            "candidates": 0,
            "updated_segments": 0,
            "stats": None,
            "script": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_llm_annotate_worker,
        args=(job_id, book_id, book, script, cfg, req.chapter_index),
        daemon=True,
    )
    thread.start()
    return {"ok": True, "job_id": job_id}


@app.get("/api/llm-director/job/{job_id}")
def api_get_llm_job(job_id: str) -> dict[str, Any]:
    """Возвращает текущий прогресс и результат фоновой задачи LLM-разметки."""
    with _LLM_LOCK:
        job = _LLM_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Задача LLM-разметки не найдена.")
    return job


# ==============================================================================
# Озвучка в реальном времени и экспорт аудиокниг по главам
# ==============================================================================


@app.post("/api/tts/speak")
def api_tts_speak(req: SpeakRequest) -> Response:
    """Синтезирует один абзац книги (одним голосом или многоголосо по ролям) и отдаёт WAV."""
    t0 = time.perf_counter()
    dictionary = load_dictionary()
    p_per, p_com, p_dash, p_excl, p_semi = adjust_pauses_for_block(
        req.block_type,
        period_pause_ms=req.period_pause_ms,
        comma_pause_ms=req.comma_pause_ms,
        dash_pause_ms=req.dash_pause_ms,
        exclamation_pause_ms=req.exclamation_pause_ms,
        semicolon_pause_ms=req.semicolon_pause_ms,
    )

    has_drama_emotion = False
    single_drama_emotion: str | None = None
    try:
        if req.drama_segments:
            raw_wav, orig_sr, has_drama_emotion, single_drama_emotion = _synthesize_drama_segments(
                req.drama_segments,
                dictionary=dictionary,
                convert_numbers=req.convert_numbers,
                auto_stress=req.auto_stress,
                silero_pitch=req.silero_pitch,
                sample_rate=req.sample_rate,
                period_pause_ms=p_per,
                comma_pause_ms=p_com,
                dash_pause_ms=p_dash,
                exclamation_pause_ms=p_excl,
                semicolon_pause_ms=p_semi,
                intonation_excl_amount=req.intonation_excl_amount,
                intonation_quest_amount=req.intonation_quest_amount,
                speaker_switch_pause_ms=req.speaker_switch_pause_ms,
                narrative_contour_st=req.narrative_contour_st,
            )
            if raw_wav.size == 0:
                # Декоративные разделители («***», «---») не должны прерывать чтение: отдаём мягкую паузу тишины.
                silence_wav = np.zeros(int(req.sample_rate * 0.45), dtype=np.float32)
                return Response(content=encode_wav_bytes(silence_wav, req.sample_rate), media_type="audio/wav")
        else:
            if not (req.text or "").strip():
                raise HTTPException(status_code=400, detail="Пустой фрагмент текста.")
            normalized = normalize_book_text(
                req.text,
                dictionary=dictionary,
                convert_numbers=req.convert_numbers,
                apply_stress=req.auto_stress,
            )
            if not normalized:
                # Если исходная строка содержала только символы-разделители («***», «• • •»),
                # возвращаем короткую WAV-паузу перехода сцены вместо ошибки HTTP 400.
                silence_wav = np.zeros(int(req.sample_rate * 0.45), dtype=np.float32)
                return Response(content=encode_wav_bytes(silence_wav, req.sample_rate), media_type="audio/wav")

            raw_wav, orig_sr, _ = _synthesize_raw_routed(
                text=normalized,
                speaker=req.speaker,
                silero_rate=req.silero_rate,
                silero_pitch=req.silero_pitch,
                requested_sr=req.sample_rate,
                period_pause_ms=p_per,
                comma_pause_ms=p_com,
                dash_pause_ms=p_dash,
                exclamation_pause_ms=p_excl,
                semicolon_pause_ms=p_semi,
                intonation_excl_amount=req.intonation_excl_amount,
                intonation_quest_amount=req.intonation_quest_amount,
                narrative_contour_st=req.narrative_contour_st,
            )
    except HTTPException:
        raise
    except Exception as exc:
        preview = (req.text or "").strip()[:80]
        drama_cnt = len(req.drama_segments) if req.drama_segments else 0
        _TTS_LOGGER.exception(
            "Сбой /api/tts/speak (speaker=%s, drama_segs=%d, preview=%r)",
            req.speaker,
            drama_cnt,
            preview,
        )
        err_detail = str(exc).strip()
        err_text = f"{type(exc).__name__}: {err_detail}" if err_detail else type(exc).__name__
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка синтеза [{get_log_context()}]: {err_text}",
        ) from exc

    dsp_cfg = req.dsp.to_config() if req.dsp is not None else None
    target_lufs_val = (
        get_emotion_target_lufs(single_drama_emotion, -18.0) if single_drama_emotion else -18.0
    )
    processed, final_sr = postprocess_audio(
        raw_wav,
        orig_sr=orig_sr,
        target_sr=req.sample_rate,
        dsp=dsp_cfg,
        block_type=req.block_type,
        stanza_end=req.stanza_end,
        target_lufs=target_lufs_val,
        preserve_dynamics=bool(has_drama_emotion and single_drama_emotion is None),
    )
    wav_bytes = encode_wav_bytes(processed, final_sr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if req.drama_segments:
        total_chars = sum(len(s.text or "") for s in req.drama_segments)
        uses_studio = any((s.speaker or "").startswith("studio:") for s in req.drama_segments)
        uses_onnx = any((s.speaker or "").startswith("onnx:") for s in req.drama_segments)
        target_logger = _STUDIO_LOGGER if uses_studio else (_ONNX_LOGGER if uses_onnx else _TTS_LOGGER)
        target_logger.info(
            "Синтез drama=%d сегм. (%d симв., sr=%d) за %.0f мс",
            len(req.drama_segments),
            total_chars,
            orig_sr,
            elapsed_ms,
        )
    else:
        spk_id = req.speaker or ""
        target_logger = (
            _STUDIO_LOGGER
            if spk_id.startswith("studio:")
            else (_ONNX_LOGGER if spk_id.startswith("onnx:") else _TTS_LOGGER)
        )
        target_logger.info(
            "Синтез speaker=%s (%d симв., sr=%d) за %.0f мс",
            req.speaker,
            len((req.text or "").strip()),
            orig_sr,
            elapsed_ms,
        )
    return Response(content=wav_bytes, media_type="audio/wav")


def _export_worker(
    job_id: str,
    book: dict[str, Any],
    req: ExportBookRequest,
    ctrl: _ExportJobControl,
) -> None:
    """Фоновый воркер экспорта главы/книги в WAV или M4B с паузой, отменой, ETA и подробным логом."""
    with log_context(f"job={job_id[-10:]}"):
        _export_worker_impl(job_id, book, req, ctrl)


def _export_worker_impl(
    job_id: str,
    book: dict[str, Any],
    req: ExportBookRequest,
    ctrl: _ExportJobControl,
) -> None:
    """Внутренняя реализация фонового экспорта внутри контекста логирования job=..."""
    dictionary = load_dictionary()
    dsp_cfg = req.dsp.to_config() if req.dsp is not None else None
    drama_script = _load_drama_script(str(book["id"])) if req.use_drama else None
    drama_active = bool(drama_script and drama_script.get("enabled"))
    drama_switch_pause = int((drama_script or {}).get("speaker_switch_pause_ms", 140))
    export_fmt = "m4b" if str(req.export_format or "wav").strip().lower() == "m4b" else "wav"
    q_prof = str(req.quality_profile or "fast").strip().lower()
    if q_prof not in ("fast", "hybrid", "studio"):
        q_prof = "fast"
    asr_mode = str(req.asr_verify_mode or "fast").strip().lower()
    if asr_mode not in ("off", "fast", "strict"):
        asr_mode = "fast"

    use_any_studio = (q_prof in ("hybrid", "studio") or (req.speaker or "").startswith("studio:"))
    if q_prof == "studio" and not studio_engine.is_installed():
        with _EXPORT_LOCK:
            _EXPORT_JOBS[job_id].update(
                {
                    "status": "error",
                    "error": "Режим «Полная студия» требует установленной модели Fun-CosyVoice3-0.5B в models/cosyvoice3/.",
                }
            )
        _EXPORT_CONTROLS.pop(job_id, None)
        return

    suffix = "_drama" if drama_active else ""
    if q_prof == "studio":
        suffix += "_studio"
    elif q_prof == "hybrid":
        suffix += "_hybrid"
    book_slug = slugify_filename(book["title"], "book")
    book_folder = AUDIOBOOKS_DIR / f"{book_slug}_{book['id'][:6]}{suffix}"
    book_folder.mkdir(parents=True, exist_ok=True)

    chapters = book["chapters"]
    if req.chapter_index is not None:
        chapters = [c for c in chapters if c["index"] == req.chapter_index]

    paragraphs = book["paragraphs"]
    total_paragraphs = sum(c["paragraph_count"] for c in chapters)
    done_paragraphs = 0
    exported_files: list[dict[str, Any]] = []
    temp_m4b_specs: list[M4bChapterSpec] = []
    asr_stats: dict[str, int] = {"studio_segments": 0, "retries": 0, "fallbacks": 0}
    started_at = time.perf_counter()
    paused_total_sec = 0.0

    def _cancel_check() -> bool:
        return ctrl.cancel_event.is_set()

    def _pause_wait() -> None:
        nonlocal paused_total_sec
        paused_total_sec += _check_export_pause_cancel(job_id, ctrl)

    _export_log(
        job_id,
        f"Старт экспорта: «{book['title']}» | формат={export_fmt.upper()} | профиль={q_prof} | "
        f"ASR={asr_mode} | спектакль={drama_active} | глав={len(chapters)} | абз={total_paragraphs}",
    )

    try:
        _pause_wait()
        # В режиме полной студии предварительно создаём недостающие авто-эталоны и освобождаем VRAM от Silero.
        if q_prof == "studio":
            with _EXPORT_LOCK:
                _EXPORT_JOBS[job_id]["status_detail"] = "Подготовка голосовых эталонов и загрузка CosyVoice 3.0..."

            def _pre_ref(t: str, s: str) -> tuple[np.ndarray, int]:
                w, sr_r, _ = _synthesize_raw_routed(
                    text=t,
                    speaker=s,
                    silero_rate="medium",
                    silero_pitch="medium",
                    requested_sr=req.sample_rate,
                    period_pause_ms=260,
                    comma_pause_ms=180,
                    dash_pause_ms=300,
                    exclamation_pause_ms=300,
                    semicolon_pause_ms=220,
                    intonation_excl_amount=40,
                    intonation_quest_amount=40,
                )
                return w, sr_r

            if drama_active and drama_script is not None:
                needed_speakers: set[str] = set()
                for ch_item in chapters:
                    for p_i in range(ch_item["start_paragraph"], ch_item["end_paragraph"] + 1):
                        for d_seg in _resolve_drama_segments_for_paragraph(
                            p_i, paragraphs[p_i]["text"], drama_script
                        ):
                            if d_seg.speaker and not d_seg.speaker.startswith("studio:"):
                                needed_speakers.add(d_seg.speaker)
                for rspk in sorted(needed_speakers):
                    _pause_wait()
                    studio_engine._resolve_reference(rspk, fallback_synth_fn=_pre_ref)
            elif not (req.speaker or "").startswith("studio:"):
                studio_engine._resolve_reference(req.speaker, fallback_synth_fn=_pre_ref)
            engine.unload()

        for ch in chapters:
            _pause_wait()
            ch_started = time.perf_counter()
            ch_chunks: list[np.ndarray] = []
            end_p = ch["end_paragraph"]
            _export_log(job_id, f"Глава {ch['index'] + 1}: «{ch['title']}» ({ch['paragraph_count']} абз.)")

            for p_idx in range(ch["start_paragraph"], end_p + 1):
                _pause_wait()
                para_t0 = time.perf_counter()
                p_obj = paragraphs[p_idx]
                p_text = p_obj["text"]
                p_block_type = str(p_obj.get("block_type") or ("title" if p_obj.get("is_title") else "prose"))
                p_stanza_end = bool(p_obj.get("stanza_end", False))
                p_group_id = p_obj.get("group_id")

                p_per, p_com, p_dash, p_excl, p_semi = adjust_pauses_for_block(
                    p_block_type,
                    period_pause_ms=req.period_pause_ms,
                    comma_pause_ms=req.comma_pause_ms,
                    dash_pause_ms=req.dash_pause_ms,
                    exclamation_pause_ms=req.exclamation_pause_ms,
                    semicolon_pause_ms=req.semicolon_pause_ms,
                )

                raw_wav: np.ndarray | None = None
                orig_sr = req.sample_rate
                has_drama_emotion = False
                single_drama_emotion: str | None = None

                if drama_active and drama_script is not None:
                    segs = _resolve_drama_segments_for_paragraph(p_idx, p_text, drama_script)
                    if segs:
                        seg_wav, seg_sr, has_drama_emotion, single_drama_emotion = _synthesize_drama_segments(
                            segs,
                            dictionary=dictionary,
                            convert_numbers=req.convert_numbers,
                            auto_stress=req.auto_stress,
                            silero_pitch=req.silero_pitch,
                            sample_rate=req.sample_rate,
                            period_pause_ms=p_per,
                            comma_pause_ms=p_com,
                            dash_pause_ms=p_dash,
                            exclamation_pause_ms=p_excl,
                            semicolon_pause_ms=p_semi,
                            intonation_excl_amount=req.intonation_excl_amount,
                            intonation_quest_amount=req.intonation_quest_amount,
                            speaker_switch_pause_ms=drama_switch_pause,
                            narrative_contour_st=req.narrative_contour_st,
                            quality_profile=q_prof,
                            asr_verify_mode=asr_mode,
                            asr_stats=asr_stats,
                            cancel_check=_cancel_check,
                            pause_wait=_pause_wait,
                            job_id=job_id,
                        )
                        if seg_wav.size > 0:
                            raw_wav = seg_wav
                            orig_sr = seg_sr
                else:
                    norm = normalize_book_text(
                        p_text,
                        dictionary=dictionary,
                        convert_numbers=req.convert_numbers,
                        apply_stress=req.auto_stress,
                    )
                    if norm:
                        use_studio_single = (
                            q_prof == "studio" or (req.speaker or "").startswith("studio:")
                        ) and studio_engine.is_installed()
                        if use_studio_single:
                            def _fb_single(fb_text: str, fb_spk: str) -> tuple[np.ndarray, int]:
                                w, s_r, _ = _synthesize_raw_routed(
                                    text=fb_text,
                                    speaker=fb_spk,
                                    silero_rate=req.silero_rate,
                                    silero_pitch=req.silero_pitch,
                                    requested_sr=req.sample_rate,
                                    period_pause_ms=p_per,
                                    comma_pause_ms=p_com,
                                    dash_pause_ms=p_dash,
                                    exclamation_pause_ms=p_excl,
                                    semicolon_pause_ms=p_semi,
                                    intonation_excl_amount=req.intonation_excl_amount,
                                    intonation_quest_amount=req.intonation_quest_amount,
                                    narrative_contour_st=req.narrative_contour_st,
                                )
                                return w, s_r

                            raw_wav, orig_sr, meta = studio_engine.synthesize_verified(
                                text=norm,
                                speaker=req.speaker,
                                emotion="neutral",
                                silero_rate=req.silero_rate,
                                asr_mode=asr_mode,
                                fallback_synth_fn=_fb_single,
                                cancel_check=_cancel_check,
                                pause_wait=_pause_wait,
                            )
                            if meta.get("engine") == "cancelled" or _cancel_check():
                                raise _ExportCancelled()
                            asr_stats["studio_segments"] += 1
                            retries = max(0, int(meta.get("attempts", 1)) - 1)
                            asr_stats["retries"] += retries
                            if meta.get("fallback_used"):
                                asr_stats["fallbacks"] += 1
                            if retries > 0 or meta.get("fallback_used"):
                                _export_log(
                                    job_id,
                                    f"Абзац {p_idx + 1} ({len(norm)} симв.): попыток={meta.get('attempts')}, "
                                    f"фолбэк={bool(meta.get('fallback_used'))}"
                                    + (f", причина={meta.get('reason')}" if meta.get("reason") else ""),
                                )
                        else:
                            raw_wav, orig_sr, _ = _synthesize_raw_routed(
                                text=norm,
                                speaker=req.speaker,
                                silero_rate=req.silero_rate,
                                silero_pitch=req.silero_pitch,
                                requested_sr=req.sample_rate,
                                period_pause_ms=p_per,
                                comma_pause_ms=p_com,
                                dash_pause_ms=p_dash,
                                exclamation_pause_ms=p_excl,
                                semicolon_pause_ms=p_semi,
                                intonation_excl_amount=req.intonation_excl_amount,
                                intonation_quest_amount=req.intonation_quest_amount,
                                narrative_contour_st=req.narrative_contour_st,
                            )

                if _cancel_check():
                    raise _ExportCancelled()

                if raw_wav is not None and raw_wav.size > 0:
                    exp_target_lufs = (
                        get_emotion_target_lufs(single_drama_emotion, -18.0) if single_drama_emotion else -18.0
                    )
                    proc, final_sr = postprocess_audio(
                        raw_wav,
                        orig_sr=orig_sr,
                        target_sr=req.sample_rate,
                        dsp=dsp_cfg,
                        block_type=p_block_type,
                        stanza_end=p_stanza_end,
                        target_lufs=exp_target_lufs,
                        preserve_dynamics=bool(has_drama_emotion and single_drama_emotion is None),
                    )
                    ch_chunks.append(proc)

                    next_obj = paragraphs[p_idx + 1] if p_idx < end_p else None
                    next_bt = (
                        str(next_obj.get("block_type") or ("title" if next_obj.get("is_title") else "prose"))
                        if next_obj is not None
                        else None
                    )
                    next_gid = next_obj.get("group_id") if next_obj is not None else None
                    pause_ms = compute_inter_paragraph_pause_ms(
                        block_type=p_block_type,
                        stanza_end=p_stanza_end,
                        group_id=p_group_id,
                        next_block_type=next_bt,
                        next_group_id=next_gid,
                        base_pause_ms=req.paragraph_pause_ms,
                    )
                    if pause_ms > 0:
                        pause_samples = int(final_sr * pause_ms / 1000.0)
                        if pause_samples > 0:
                            ch_chunks.append(np.zeros(pause_samples, dtype=np.float32))

                done_paragraphs += 1
                para_sec = max(0.01, time.perf_counter() - para_t0)
                active_elapsed = max(0.01, (time.perf_counter() - started_at) - paused_total_sec)
                avg_para = active_elapsed / float(done_paragraphs)
                rem_paras = max(0, total_paragraphs - done_paragraphs)
                eta_sec = avg_para * float(rem_paras)

                detail = (
                    f"Абзац {done_paragraphs}/{total_paragraphs} · {para_sec:.1f} с · "
                    f"осталось ~{_fmt_duration_human(eta_sec)}"
                )
                with _EXPORT_LOCK:
                    _EXPORT_JOBS[job_id].update(
                        {
                            "done": done_paragraphs,
                            "current_chapter": ch["title"],
                            "asr_stats": dict(asr_stats),
                            "elapsed_sec": round(active_elapsed, 1),
                            "avg_para_sec": round(avg_para, 2),
                            "eta_sec": round(eta_sec, 1),
                            "last_para_sec": round(para_sec, 2),
                            "status_detail": detail,
                        }
                    )

                if para_sec >= 4.0 or done_paragraphs % 15 == 0 or done_paragraphs == total_paragraphs:
                    _export_log(
                        job_id,
                        f"Прогресс {done_paragraphs}/{total_paragraphs}: посл.={para_sec:.2f} с, "
                        f"ср.={avg_para:.2f} с/абз, прошло={_fmt_duration_human(active_elapsed)}, "
                        f"ETA={_fmt_duration_human(eta_sec)}",
                    )

            _pause_wait()
            if ch_chunks:
                combined = np.concatenate(ch_chunks)
                if export_fmt == "m4b":
                    tmp_wav = book_folder / f"._tmp_ch_{ch['index'] + 1:03d}.wav"
                    duration = save_wav_file(tmp_wav, combined, req.sample_rate)
                    temp_m4b_specs.append(
                        M4bChapterSpec(title=str(ch["title"]), wav_path=tmp_wav, duration_sec=duration)
                    )
                else:
                    ch_name = f"{ch['index'] + 1:03d}_{slugify_filename(ch['title'], 'chapter')}.wav"
                    out_path = book_folder / ch_name
                    duration = save_wav_file(out_path, combined, req.sample_rate)
                    exported_files.append(
                        {
                            "name": ch_name,
                            "chapter_title": ch["title"],
                            "duration": duration,
                            "full_path": str(out_path),
                        }
                    )
                _export_log(
                    job_id,
                    f"Глава {ch['index'] + 1} готова ({duration:.1f} с аудио) за {time.perf_counter() - ch_started:.1f} с",
                )

        if export_fmt == "m4b" and temp_m4b_specs:
            _pause_wait()
            with _EXPORT_LOCK:
                _EXPORT_JOBS[job_id]["current_chapter"] = "Сборка M4B с главами и обложкой..."
                _EXPORT_JOBS[job_id]["status_detail"] = "Кодирование AAC M4B (ffmpeg)..."
            _export_log(job_id, f"Запуск сборки M4B ({len(temp_m4b_specs)} гл.)...")

            if req.chapter_index is not None and len(temp_m4b_specs) == 1:
                m4b_name = f"{chapters[0]['index'] + 1:03d}_{slugify_filename(chapters[0]['title'], 'chapter')}.m4b"
                m4b_title = f"{book['title']} — {chapters[0]['title']}"
            else:
                m4b_name = f"{book_slug}{suffix}.m4b"
                m4b_title = str(book["title"])

            m4b_path = book_folder / m4b_name

            def _set_ffmpeg(proc: subprocess.Popen[str] | None) -> None:
                with _EXPORT_LOCK:
                    ctrl.ffmpeg_proc = proc

            try:
                total_dur = build_m4b_from_chapter_wavs(
                    output_path=m4b_path,
                    chapters=temp_m4b_specs,
                    book_title=m4b_title,
                    author=str(book.get("author") or "Неизвестный автор"),
                    cover_data_url=book.get("cover_data_url"),
                    bitrate_kbps=96,
                    cancel_check=_cancel_check,
                    on_proc_started=_set_ffmpeg,
                )
            except InterruptedError as exc:
                raise _ExportCancelled(str(exc)) from exc

            exported_files.append(
                {
                    "name": m4b_name,
                    "chapter_title": f"Аудиокнига M4B ({len(temp_m4b_specs)} гл.)",
                    "duration": total_dur,
                    "full_path": str(m4b_path),
                }
            )

        total_active = max(0.01, (time.perf_counter() - started_at) - paused_total_sec)
        _export_log(
            job_id,
            f"Экспорт завершён за {_fmt_duration_human(total_active)}. "
            f"Сегм.студии={asr_stats['studio_segments']}, ретраев={asr_stats['retries']}, фолбэков={asr_stats['fallbacks']}.",
        )
        with _EXPORT_LOCK:
            _EXPORT_JOBS[job_id].update(
                {
                    "status": "done",
                    "status_detail": f"Готово за {_fmt_duration_human(total_active)}",
                    "elapsed_sec": round(total_active, 1),
                    "eta_sec": 0.0,
                    "output_dir": str(book_folder),
                    "files": exported_files,
                    "asr_stats": dict(asr_stats),
                }
            )
    except _ExportCancelled:
        total_active = max(0.01, (time.perf_counter() - started_at) - paused_total_sec)
        _export_log(job_id, f"Экспорт отменён пользователем на {done_paragraphs}/{total_paragraphs} абз.")
        with _EXPORT_LOCK:
            _EXPORT_JOBS[job_id].update(
                {
                    "status": "cancelled",
                    "status_detail": "Экспорт отменён пользователем",
                    "elapsed_sec": round(total_active, 1),
                    "eta_sec": 0.0,
                    "output_dir": str(book_folder) if exported_files else "",
                    "files": exported_files,
                    "asr_stats": dict(asr_stats),
                    "error": None,
                }
            )
    except Exception as exc:
        err_detail = str(exc).strip()
        err_text = f"{type(exc).__name__}: {err_detail}" if err_detail else type(exc).__name__
        _EXPORT_LOGGER.exception("Сбой задачи экспорта %s: %s", job_id, err_text)
        _export_log(job_id, f"Ошибка экспорта: {err_text}", level=logging.ERROR, to_file=False)
        with _EXPORT_LOCK:
            _EXPORT_JOBS[job_id].update({"status": "error", "error": err_text})
    finally:
        # Гарантированно удаляем временные WAV-файлы глав после сборки M4B (или при отмене/ошибке).
        for spec in temp_m4b_specs:
            try:
                spec.wav_path.unlink(missing_ok=True)
            except OSError:
                pass
        with _EXPORT_LOCK:
            _EXPORT_CONTROLS.pop(job_id, None)
        # Авто-выгрузка CosyVoice 3.0 из VRAM и GigaAM-v3-CTC из RAM сразу после окончания студийного экспорта.
        if use_any_studio:
            studio_engine.unload()
            shared_asr_verifier.unload()


@app.post("/api/books/{book_id}/export")
def api_export_book(book_id: str, req: ExportBookRequest) -> dict[str, Any]:
    """Запускает фоновый экспорт выбранной главы или всей книги в WAV или M4B."""
    book = _load_parsed_book(book_id)
    chapters = book["chapters"]
    if req.chapter_index is not None:
        chapters = [c for c in chapters if c["index"] == req.chapter_index]
        if not chapters:
            raise HTTPException(status_code=404, detail="Указанная глава не найдена.")

    total = sum(c["paragraph_count"] for c in chapters)
    job_id = f"{book_id}_{int(datetime.now().timestamp() * 1000)}"
    ctrl = _ExportJobControl()
    with _EXPORT_LOCK:
        _EXPORT_CONTROLS[job_id] = ctrl
        _EXPORT_JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "status_detail": "Запуск...",
            "done": 0,
            "total": total,
            "current_chapter": chapters[0]["title"],
            "files": [],
            "output_dir": "",
            "asr_stats": {"studio_segments": 0, "retries": 0, "fallbacks": 0},
            "elapsed_sec": 0.0,
            "avg_para_sec": 0.0,
            "eta_sec": 0.0,
            "last_para_sec": 0.0,
            "log_tail": [],
            "error": None,
        }

    thread = threading.Thread(target=_export_worker, args=(job_id, book, req, ctrl), daemon=True)
    thread.start()
    return {"ok": True, "job_id": job_id, "total": total}


@app.get("/api/export/logs")
def api_export_logs(lines: int = 120) -> dict[str, Any]:
    """Возвращает последние строки файла data/logs/export.log для диагностики конвертации."""
    try:
        data = read_log_tail("export", lines)
        return {"path": data["path"], "lines": data["lines"]}
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось прочитать лог экспорта: {exc}") from exc


@app.get("/api/logs")
def api_list_logs() -> dict[str, Any]:
    """Возвращает перечень всех доменных журналов диагностики и их размеры в data/logs/."""
    return {"dir": str(LOGS_DIR), "files": list_log_files()}


@app.get("/api/logs/{domain}")
def api_get_domain_log(domain: str, lines: int = 200) -> dict[str, Any]:
    """Возвращает последние N строк выбранного доменного журнала по белому списку доменов."""
    try:
        return read_log_tail(domain, lines)
    except KeyError:
        available = ", ".join(LOG_DOMAINS.keys())
        raise HTTPException(
            status_code=404,
            detail=f"Неизвестный домен лога: '{domain}'. Доступные: {available}.",
        ) from None
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось прочитать лог '{domain}': {exc}") from exc


@app.post("/api/logs/open-folder")
def api_open_logs_folder() -> dict[str, Any]:
    """Открывает папку data/logs/ с файлами диагностики в Проводнике Windows."""
    ensure_directories()
    if sys.platform == "win32":
        os.startfile(str(LOGS_DIR))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(LOGS_DIR)])
    return {"ok": True, "path": str(LOGS_DIR)}


@app.post("/api/export/{job_id}/pause")
def api_pause_export(job_id: str) -> dict[str, Any]:
    """Ставит активную задачу экспорта на паузу после завершения текущего шага."""
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
        ctrl = _EXPORT_CONTROLS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Задача экспорта не найдена.")
        if ctrl and job.get("status") == "running":
            ctrl.pause_event.clear()
            job["status"] = "paused"
            job["status_detail"] = "Приостановка..."
        return {"ok": True, "status": job["status"]}


@app.post("/api/export/{job_id}/resume")
def api_resume_export(job_id: str) -> dict[str, Any]:
    """Снимает задачу экспорта с паузы."""
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
        ctrl = _EXPORT_CONTROLS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Задача экспорта не найдена.")
        if ctrl and job.get("status") == "paused":
            ctrl.pause_event.set()
            job["status"] = "running"
            job["status_detail"] = "Возобновление..."
        return {"ok": True, "status": job["status"]}


@app.post("/api/export/{job_id}/cancel")
def api_cancel_export(job_id: str) -> dict[str, Any]:
    """Отменяет активный или приостановленный экспорт (включая остановку ffmpeg при сборке M4B)."""
    proc_to_stop: subprocess.Popen[str] | None = None
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
        ctrl = _EXPORT_CONTROLS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Задача экспорта не найдена.")
        if ctrl and job.get("status") in ("running", "paused"):
            ctrl.cancel_event.set()
            ctrl.pause_event.set()
            proc_to_stop = ctrl.ffmpeg_proc
            job["status"] = "cancelling"
            job["status_detail"] = "Отмена экспорта..."
    if proc_to_stop is not None:
        try:
            proc_to_stop.terminate()
        except Exception:
            pass
    with _EXPORT_LOCK:
        return {"ok": True, "status": _EXPORT_JOBS[job_id]["status"]}


@app.get("/api/export/{job_id}")
def api_export_status(job_id: str) -> dict[str, Any]:
    """Возвращает текущий прогресс фонового экспорта аудиокниги."""
    with _EXPORT_LOCK:
        job = _EXPORT_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Задача экспорта не найдена.")
    return dict(job)


@app.post("/api/audiobooks/open-folder")
def api_open_audiobooks_folder() -> dict[str, Any]:
    """Открывает папку экспортированных аудиокниг в Проводнике Windows."""
    ensure_directories()
    if sys.platform == "win32":
        os.startfile(str(AUDIOBOOKS_DIR))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(AUDIOBOOKS_DIR)])
    return {"ok": True, "path": str(AUDIOBOOKS_DIR)}


# Подключаем собранный Angular 21 фронтенд, если он уже скомпилирован.
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
