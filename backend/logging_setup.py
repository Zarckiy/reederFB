"""Централизованная настройка доменного логирования reederFB (Windows).

Разделяет журналы событий по логическим подсистемам в каталоге data/logs/:
- errors.log       — единый агрегатор всех ошибок ERROR/CRITICAL со всех модулей;
- api.log          — HTTP-запросы FastAPI, жизненный цикл сервера и сбои потоков;
- tts_silero.log   — синтез Silero v5, ONNX VITS и нормализация/ударения текста;
- tts_studio.log   — студийный CosyVoice 3.0 (CUDAGraph, spk_cache) и ASR GigaAM-v3;
- export.log       — фоновый экспорт аудиокниг WAV/M4B, пауза/отмена, ETA и ffmpeg;
- llm_director.log — локальный llama-server, ретраи 429/503, fallback-модели и ИИ-разметка;
- library.log      — импорт и парсинг книг FB2/ZIP/TXT, профили стилей и словари.

Каждая запись обогащается сквозным идентификатором контекста (req=... / job=... / llm=...)
и точным местом вызова (файл:строка (функция)) для мгновенной диагностики причин сбоев.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

from .config import LOGS_DIR

# Сквозной контекст трассировки запроса или фоновой задачи (req=xxxxxxxx / job=... / llm=...).
_LOG_CTX_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("reederfb_log_ctx", default="-")

# Единый информативный формат строки лога с миллисекундами, доменом, контекстом и местом в коде.
_LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(domain)-11s | %(ctx)-14s | "
    "%(filename)s:%(lineno)d (%(funcName)s) | %(message)s"
)
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

# Описание логических доменов логирования (белый список для API и ротации файлов).
LOG_DOMAINS: dict[str, dict[str, Any]] = {
    "errors": {
        "filename": "errors.log",
        "description": "Сводный журнал всех ошибок ERROR/CRITICAL со всех подсистем",
        "loggers": [],
        "max_bytes": 5_000_000,
        "backup_count": 5,
    },
    "api": {
        "filename": "api.log",
        "description": "HTTP API FastAPI, статусы, тайминги запросов и ошибки фоновых потоков",
        "loggers": ["reederfb.api", "reederfb.server"],
        "max_bytes": 3_000_000,
        "backup_count": 3,
    },
    "tts_silero": {
        "filename": "tts_silero.log",
        "description": "Синтез речи Silero v5, ONNX VITS, нормализация и ударения",
        "loggers": ["reederfb.tts.silero", "reederfb.tts.onnx", "reederfb.tts.text"],
        "max_bytes": 3_000_000,
        "backup_count": 3,
    },
    "tts_studio": {
        "filename": "tts_studio.log",
        "description": "Студийный синтез CosyVoice 3.0 и ASR-верификация GigaAM-v3",
        "loggers": ["reederfb.tts.studio", "reederfb.asr"],
        "max_bytes": 3_000_000,
        "backup_count": 3,
    },
    "export": {
        "filename": "export.log",
        "description": "Фоновый экспорт книг в WAV/M4B, прогресс/ETA и сборка ffmpeg",
        "loggers": ["reederfb.export", "reederfb.m4b"],
        "max_bytes": 3_000_000,
        "backup_count": 3,
    },
    "llm_director": {
        "filename": "llm_director.log",
        "description": "ИИ-режиссёр: llama-server, ретраи 429/503, fallback-модели и разметка",
        "loggers": ["reederfb.llm"],
        "max_bytes": 3_000_000,
        "backup_count": 3,
    },
    "library": {
        "filename": "library.log",
        "description": "Импорт и разбор книг FB2/ZIP/TXT, голосовые стили и словари",
        "loggers": ["reederfb.library", "reederfb.parser"],
        "max_bytes": 3_000_000,
        "backup_count": 3,
    },
}

_CONFIG_LOCK = threading.Lock()
_ACTIVE_LOGS_DIR: Path | None = None
_REEDERFB_HANDLER_TAG = "_reederfb_managed"
_EXCEPTHOOK_INSTALLED = False


def get_log_context() -> str:
    """Возвращает текущий идентификатор контекста трассировки для текущей корутины/потока."""
    return _LOG_CTX_VAR.get()


def set_log_context(value: str) -> contextvars.Token[str]:
    """Устанавливает новый идентификатор контекста трассировки и возвращает токен сброса."""
    clean = (value or "-").strip() or "-"
    return _LOG_CTX_VAR.set(clean)


def reset_log_context(token: contextvars.Token[str]) -> None:
    """Восстанавливает предыдущий идентификатор контекста трассировки."""
    _LOG_CTX_VAR.reset(token)


@contextmanager
def log_context(value: str) -> Iterator[None]:
    """Контекстный менеджер сквозного correlation ID на время обработки запроса или задачи."""
    token = set_log_context(value)
    try:
        yield
    finally:
        reset_log_context(token)


class _ContextEnricherFilter(logging.Filter):
    """Добавляет поля domain и ctx в каждую запись лога перед форматированием."""

    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name or ""
        if name.startswith("reederfb."):
            domain = name[len("reederfb.") :]
        elif name == "reederfb":
            domain = "core"
        else:
            domain = name or "root"
        # Ограничиваем длину имени домена, чтобы колонки таблицы лога оставались ровными.
        record.domain = domain[:11]
        record.ctx = get_log_context()[:14]
        return True


class _QuietPollingAccessFilter(logging.Filter):
    """Подавляет успешные (200) рутинные GET-поллинги прогресса экспорта и LLM-задач в uvicorn.access."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        method = ""
        path = ""
        status_code: int | None = None

        if isinstance(args, tuple) and len(args) >= 5:
            method = str(args[1]).upper()
            path = str(args[2])
            try:
                status_code = int(args[4])
            except (TypeError, ValueError):
                status_code = None
        else:
            msg = record.getMessage()
            if '"GET /api/export/' in msg and '"GET /api/export/logs' not in msg and msg.rstrip().endswith("200"):
                return False
            if '"GET /api/llm-director/job/' in msg and msg.rstrip().endswith("200"):
                return False
            return True

        if method == "GET" and status_code == 200:
            if path.startswith("/api/export/") and not path.startswith("/api/export/logs"):
                return False
            if path.startswith("/api/llm-director/job/"):
                return False
        return True


def _clear_managed_handlers(target_logger: logging.Logger) -> None:
    """Закрывает и удаляет ранее созданные хэндлеры reederFB на указанном логгере."""
    kept: list[logging.Handler] = []
    for h in target_logger.handlers:
        if getattr(h, _REEDERFB_HANDLER_TAG, False):
            try:
                h.close()
            except Exception:
                pass
        else:
            kept.append(h)
    target_logger.handlers = kept


def _make_formatter() -> logging.Formatter:
    """Создаёт единый форматтер записей для всех файловых и консольных журналов."""
    return logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)


def _install_thread_excepthook() -> None:
    """Перехватывает необработанные исключения в фоновых потоках и пишет их в errors.log/api.log."""
    global _EXCEPTHOOK_INSTALLED
    if _EXCEPTHOOK_INSTALLED:
        return
    prev_hook = getattr(threading, "excepthook", None)

    def _reederfb_thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if issubclass(args.exc_type, SystemExit):
            return
        thread_name = args.thread.name if args.thread is not None else "unknown"
        logging.getLogger("reederfb.server").error(
            "Необработанное исключение в фоновом потоке '%s'",
            thread_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        if prev_hook is not None:
            try:
                prev_hook(args)
            except Exception:
                pass

    threading.excepthook = _reederfb_thread_excepthook
    _EXCEPTHOOK_INSTALLED = True


def get_logger(name: str) -> logging.Logger:
    """Возвращает настроенный доменный логгер пакета reederfb."""
    return logging.getLogger(name)


def configure_logging(logs_dir: Path | None = None) -> dict[str, Path]:
    """Идемпотентно инициализирует все 7 журналов с ротацией, агрегатором ошибок и фильтрами."""
    global _ACTIVE_LOGS_DIR
    target_dir = (logs_dir or LOGS_DIR).resolve()

    with _CONFIG_LOCK:
        if _ACTIVE_LOGS_DIR == target_dir:
            return {dom: target_dir / str(cfg["filename"]) for dom, cfg in LOG_DOMAINS.items()}

        target_dir.mkdir(parents=True, exist_ok=True)
        formatter = _make_formatter()
        ctx_filter = _ContextEnricherFilter()

        # 1. Настраиваем корневой логгер пакета reederfb: агрегатор errors.log (ERROR+) и консоль (WARNING+).
        pkg_logger = logging.getLogger("reederfb")
        _clear_managed_handlers(pkg_logger)
        pkg_logger.setLevel(logging.INFO)
        pkg_logger.propagate = False

        err_cfg = LOG_DOMAINS["errors"]
        err_path = target_dir / str(err_cfg["filename"])
        err_handler = RotatingFileHandler(
            err_path,
            maxBytes=int(err_cfg["max_bytes"]),
            backupCount=int(err_cfg["backup_count"]),
            encoding="utf-8",
            delay=False,
        )
        err_handler.setLevel(logging.ERROR)
        err_handler.setFormatter(formatter)
        err_handler.addFilter(ctx_filter)
        setattr(err_handler, _REEDERFB_HANDLER_TAG, True)
        pkg_logger.addHandler(err_handler)

        console_handler = logging.StreamHandler(stream=sys.stderr)
        console_handler.setLevel(logging.WARNING)
        console_handler.setFormatter(formatter)
        console_handler.addFilter(ctx_filter)
        setattr(console_handler, _REEDERFB_HANDLER_TAG, True)
        pkg_logger.addHandler(console_handler)

        # 2. Создаём по одному RotatingFileHandler для каждого прикладного домена и привязываем к его логгерам.
        paths: dict[str, Path] = {"errors": err_path}
        for dom, cfg in LOG_DOMAINS.items():
            if dom == "errors":
                continue
            dom_path = target_dir / str(cfg["filename"])
            paths[dom] = dom_path

            dom_handler = RotatingFileHandler(
                dom_path,
                maxBytes=int(cfg["max_bytes"]),
                backupCount=int(cfg["backup_count"]),
                encoding="utf-8",
                delay=False,
            )
            dom_handler.setLevel(logging.INFO)
            dom_handler.setFormatter(formatter)
            dom_handler.addFilter(ctx_filter)
            setattr(dom_handler, _REEDERFB_HANDLER_TAG, True)

            for logger_name in cfg["loggers"]:
                dom_logger = logging.getLogger(logger_name)
                _clear_managed_handlers(dom_logger)
                dom_logger.setLevel(logging.INFO)
                # Оставляем propagate=True, чтобы записи ERROR+ автоматически попадали ещё и в errors.log.
                dom_logger.propagate = True
                dom_logger.addHandler(dom_handler)

        # 3. Убираем шум 200-поллинга из uvicorn.access, сохраняя все ошибки и важные запросы.
        uv_access = logging.getLogger("uvicorn.access")
        if not any(isinstance(f, _QuietPollingAccessFilter) for f in uv_access.filters):
            uv_access.addFilter(_QuietPollingAccessFilter())

        # 4. Перехватываем необработанные исключения фоновых потоков.
        _install_thread_excepthook()

        _ACTIVE_LOGS_DIR = target_dir
        return paths


def list_log_files(logs_dir: Path | None = None) -> list[dict[str, Any]]:
    """Возвращает метаданные всех логических журналов в папке data/logs/."""
    target_dir = (logs_dir or _ACTIVE_LOGS_DIR or LOGS_DIR).resolve()
    items: list[dict[str, Any]] = []
    for dom, cfg in LOG_DOMAINS.items():
        path = target_dir / str(cfg["filename"])
        exists = path.is_file()
        size_bytes = 0
        updated_at: str | None = None
        if exists:
            try:
                st = path.stat()
                size_bytes = int(st.st_size)
                updated_at = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
            except OSError:
                pass
        items.append(
            {
                "domain": dom,
                "filename": str(cfg["filename"]),
                "path": str(path),
                "description": str(cfg["description"]),
                "loggers": list(cfg["loggers"]),
                "exists": exists,
                "size_bytes": size_bytes,
                "updated_at": updated_at,
            }
        )
    return items


def read_log_tail(domain: str, lines: int = 200, logs_dir: Path | None = None) -> dict[str, Any]:
    """Читает последние N строк выбранного доменного журнала строго по белому списку доменов."""
    clean_domain = (domain or "").strip()
    if clean_domain not in LOG_DOMAINS:
        raise KeyError(clean_domain)
    n = max(10, min(2000, int(lines)))
    target_dir = (logs_dir or _ACTIVE_LOGS_DIR or LOGS_DIR).resolve()
    cfg = LOG_DOMAINS[clean_domain]
    path = target_dir / str(cfg["filename"])
    if not path.is_file():
        return {
            "domain": clean_domain,
            "filename": str(cfg["filename"]),
            "path": str(path),
            "description": str(cfg["description"]),
            "lines": [],
        }
    all_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {
        "domain": clean_domain,
        "filename": str(cfg["filename"]),
        "path": str(path),
        "description": str(cfg["description"]),
        "lines": all_lines[-n:],
    }
