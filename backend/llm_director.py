"""ИИ-режиссёр для раздела «Аудиоспектакль» (OpenAI-совместимый клиент, 0 внешних зависимостей).

Поддерживает как полностью бесплатные локальные LLM (llama.cpp `llama-server`, Ollama, LM Studio
на RTX 4070 8 ГБ VRAM с Qwen3-8B / Qwen2.5-7B Q4_K_M), так и облачные BYOK API.

Ключевые оптимизации для скорости и нулевой/минимальной стоимости:
1. Пре-фильтр повествования: нейтральные описательные абзацы без прямой речи и речевых
   маркеров не отправляются в LLM (экономия ~55–65% токенов и времени GPU), но 1–2 абзаца
   перед диалогом передаются как read-only контекст для точной атрибуции ролей.
2. Ультракомпактный JSON-выход без копирования текста книги: LLM возвращает только индексы
   `(p, i, c, e)` — в 4–5 раз меньше выходных токенов и 0% риска искажения текста книги.
3. Устойчивый парсинг ответа: корректно вырезает блоки `<think>...</think>` (Qwen3) и markdown.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from .audio_utils import VALID_EMOTIONS
from .config import (
    LLAMA_TOOLS_DIR,
    LLM_DIRECTOR_CONFIG_PATH,
    LLM_MODELS_DIR,
    SILERO_SPEAKERS,
    ensure_directories,
)

# Палитра контрастных цветов для новых персонажей, обнаруженных LLM-режиссёром.
_CHAR_COLORS: tuple[str, ...] = (
    "#5b8cff",
    "#f07178",
    "#34c77b",
    "#f5a623",
    "#b48ead",
    "#39c5cf",
    "#e06c75",
    "#98c379",
    "#d19a66",
    "#61afef",
    "#c678dd",
    "#56b6c2",
    "#ff8c69",
    "#7ec8e3",
)

# Регулярные выражения пре-фильтра: прямая речь, эмоциональные и речевые/мысленные маркеры.
_DIALOGUE_MARK_RE = re.compile(r"(?:^\s*[—–\-]\s|[«»„“\"])")
_EMOTION_CUE_RE = re.compile(
    r"(?:!|\?|…|\.{3}|\b(?:прошепт|шепн|шепта|шёпот|шепот|крикн|крича|рявкн|гаркн|заор|"
    r"воскликн|подума|мысленн|про\s+себя|вздохн|всхлипн|заплак|грустн|печальн|устал|"
    r"рассмея|засмея|радостн|весел|восторж|прошип|зло\b|яростн|гневно|испуган)\w*)",
    re.IGNORECASE,
)
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_RETRY_DELAYS_SEC: tuple[float, ...] = (2.5, 5.0, 10.0, 18.0, 28.0)
# Резервные Flash-модели Google Gemini для автоматического переключения при затяжном 503/429.
_GEMINI_FALLBACK_MODELS: dict[str, tuple[str, ...]] = {
    "gemini-3.5-flash-lite": ("gemini-3.1-flash-lite", "gemini-2.5-flash"),
    "gemini-3.1-flash-lite": ("gemini-3.5-flash-lite", "gemini-2.5-flash"),
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
logger = logging.getLogger("reederfb.llm")

# Общие ролевые обозначения, которые не должны поглощать личные имена при LLM-слиянии merge_chars.
_GENERIC_ROLE_NAMES = frozenset({
    "старик", "старуха", "старушка", "дед", "дедушка", "бабушка", "бабка",
    "мужчина", "женщина", "парень", "девушка", "мальчик", "девочка", "юноша",
    "незнакомец", "незнакомка", "призрак", "голос", "тень", "путник", "гость",
    "хозяин", "хозяйка", "сосед", "соседка", "охранник", "сторож", "солдат",
    "офицер", "капитан", "доктор", "врач", "учитель", "священник", "монах",
    "воин", "бандит", "сталкер", "водитель", "пилот", "слуга", "служанка",
    "собеседник", "собеседник 1", "собеседник 2", "прохожий", "прохожая",
    "мужик", "баба", "пацан", "дядька", "тётка", "тетка", "мальчишка", "девчонка",
})

# Очевидно мусорные имена, которые LLM иногда пытается добавить в new_chars.
_NON_NAME_STOPWORDS = frozenset({
    "он", "она", "оно", "они", "я", "мы", "вы", "ты", "так", "сейчас", "иногда",
    "ну", "да", "нет", "вот", "там", "тут", "здесь", "потом", "тогда", "вдруг",
    "уходи", "брось", "унести", "встань", "стой", "молчи", "беги", "постой",
    "зоне", "зона", "ситроена", "глок", "абакана", "цитадель", "убежище", "неизвестный",
    "автор", "рассказчик", "narrator", "кто-то", "что-то", "чей-то",
})


def _is_generic_role_name(name: str) -> bool:
    """Проверяет, является ли имя общим ролевым обозначением без личного имени/фамилии."""
    norm = name.strip().lower().replace("ё", "е")
    return norm in _GENERIC_ROLE_NAMES


def _is_invalid_llm_character_name(name: str) -> bool:
    """Отсекает пустые, слишком короткие, служебные или явно косвенные имена в new_chars."""
    clean = name.strip()
    if len(clean) < 2 or len(clean) > 64:
        return True
    if not re.search(r"[А-Яа-яЁёA-Za-z]", clean):
        return True
    norm = clean.lower().replace("ё", "е")
    if norm in _NON_NAME_STOPWORDS:
        return True
    parts = norm.split()
    # Отсекаем фразы из косвенных падежей («Олега Викторовича», «Дианы Соболевой»).
    if len(parts) >= 2 and re.search(
        r"(?:овича|евича|ича|овны|евны|ичны|овой|евой|иной|ову|еву|ину|овым|евым|иным|ами|ями)$",
        parts[-1],
    ):
        return True
    # Отсекаем неопределённые местоимения с частицами («Кто-то», «Чей-то»).
    if re.search(r"-(?:то|либо|нибудь|ка|де|таки)$", parts[0]):
        return True
    return False

# Системный промпт для компактной разметки ролей и эмоций без переписывания текста.
_SYSTEM_PROMPT = """Ты — опытный режиссёр русского аудиоспектакля.
Тебе подаются пронумерованные фрагменты текста книги в формате:
[p.i|cur=ID|kind] текст
и строки контекста [ctx p] текст (их размечать НЕ нужно).

Твоя задача:
1. Уточнить, какой персонаж произносит каждую реплику (или "narrator" для слов автора).
2. Назначить наиболее точную эмоцию из строго 6 вариантов:
   - neutral (обычная спокойная подача, слова автора)
   - whisper (шёпот, тихо, еле слышно, шипение)
   - angry (гнев, крик, злость, резкий приказ, раздражение)
   - sad (грусть, усталость, скорбь, жалость, вздох)
   - excited (радость, смех, восторг, сильное воодушевление)
   - thought (внутренний монолог, мысли персонажа про себя)
3. Если появился важный говорящий персонаж, которого нет в списке известных, добавь его в "new_chars". Используй ТОЛЬКО начальную (именительную) форму имени собственного (например, "Семён", "Ирина Соколова"). СТРОГО запрещено создавать роли из косвенных падежей ("Олега Викторовича", "Дианы Соболевой", "Халлека"), глаголов/наречий ("Уходи", "Брось", "Сейчас", "Так"), мест, машин, оружия или предметов ("Зоне", "Ситроена", "Глок", "Цитадель").
4. Если два ID из списка известных персонажей обозначают одного и того же человека (например, ролевое прозвище «Старик» / «Призрак» / «Дед» и личное имя «Валерьян», или имя главного героя и «Главный герой (Я)»), объедини их через "merge_chars" (предпочитая личное имя вместо ролевого, а для рассказчика от 1-го лица — «Главный герой (Я)»), и далее в "updates" используй целевой ID "into". Запрещено указывать "char_episodic_*" в качестве целевого ID "into".
5. НЕ копируй текст реплик! Верни ТОЛЬКО валидный JSON строго по схеме:
{
  "new_chars": [{"id": "char_llm_1", "name": "Имя", "gender": "male|female|unknown"}],
  "merge_chars": [{"from": "char_1", "into": "char_3"}],
  "updates": [{"p": 12, "i": 0, "c": "char_1", "e": "whisper"}]
}
Включай в "updates" только те сегменты, где нужно уточнить персонажа или задать эмоцию (или подтвердить смену)."""


@dataclass
class LlmDirectorConfig:
    """Настройки подключения к OpenAI-совместимому серверу LLM (портативному llama.cpp, Ollama или BYOK)."""

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "Qwen3-8B-Q4_K_M.gguf"
    api_key: str = ""
    temperature: float = 0.15
    batch_size: int = 18
    timeout_sec: int = 120
    # Включает пре-фильтрацию нейтрального повествования (экономия ~60% токенов и времени GPU).
    skip_neutral_prose: bool = True
    # Автоматический запуск портативного tools/llama/llama-server.exe по требованию и выгрузка VRAM после разметки.
    auto_manage_local: bool = True

    def normalized(self) -> "LlmDirectorConfig":
        """Приводит параметры к безопасным границам."""
        url = (self.base_url or "http://127.0.0.1:8080/v1").strip().rstrip("/")
        model = (self.model or "Qwen3-8B-Q4_K_M.gguf").strip()
        temp = max(0.0, min(1.0, float(self.temperature)))
        bs = max(4, min(40, int(self.batch_size)))
        tout = max(15, min(600, int(self.timeout_sec)))
        return LlmDirectorConfig(
            base_url=url,
            model=model,
            api_key=(self.api_key or "").strip(),
            temperature=temp,
            batch_size=bs,
            timeout_sec=tout,
            skip_neutral_prose=bool(self.skip_neutral_prose),
            auto_manage_local=bool(self.auto_manage_local),
        )


def find_portable_llama_server() -> Path | None:
    """Ищет портативный llama-server.exe внутри каталога tools/llama/ проекта."""
    direct = LLAMA_TOOLS_DIR / "llama-server.exe"
    if direct.is_file():
        return direct
    if LLAMA_TOOLS_DIR.is_dir():
        for cand in LLAMA_TOOLS_DIR.rglob("llama-server.exe"):
            if cand.is_file():
                return cand
    return None


def list_local_gguf_models() -> list[Path]:
    """Возвращает список установленных GGUF-моделей в models/llm/."""
    if not LLM_MODELS_DIR.is_dir():
        return []
    return sorted(
        (p for p in LLM_MODELS_DIR.glob("*.gguf") if p.is_file() and p.stat().st_size > 10_000_000),
        key=lambda p: p.name.lower(),
    )


def resolve_local_gguf_model(requested_model: str) -> Path | None:
    """Находит нужный .gguf файл по имени модели (или возвращает первый доступный в models/llm/)."""
    models = list_local_gguf_models()
    if not models:
        return None
    req = (requested_model or "").strip().lower()
    if req:
        for m in models:
            if m.name.lower() == req or m.stem.lower() == req:
                return m
        for m in models:
            if req in m.name.lower():
                return m
    return models[0]


def _parse_local_endpoint(base_url: str) -> tuple[str, int] | None:
    """Возвращает (host, port), если base_url указывает на локальный адрес 127.0.0.1 / localhost."""
    try:
        parsed = urllib.parse.urlparse(base_url)
        host = (parsed.hostname or "").lower()
        if host not in ("127.0.0.1", "localhost"):
            return None
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return "127.0.0.1", int(port)
    except Exception:
        return None


def _is_endpoint_alive(host: str, port: int, timeout: float = 1.2) -> bool:
    """Проверяет, отвечает ли уже HTTP-сервер на локальном порту (health или /v1/models)."""
    for path in ("/health", "/v1/models"):
        try:
            req = urllib.request.Request(f"http://{host}:{port}{path}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            continue
    return False


@contextmanager
def managed_local_llama_server(cfg: LlmDirectorConfig) -> Iterator[None]:
    """Контекстный менеджер автозапуска портативного llama-server.exe по требованию.

    Если на указанном локальном порту сервер ещё не поднят, а внутри reederFB установлены
    tools/llama/llama-server.exe и GGUF-модель — запускает сервер с CUDA-ускорением под
    8 ГБ VRAM, дожидается готовности /health и ГАРАНТИРОВАННО завершает процесс по выходу,
    освобождая всю видеопамять и ОЗУ.
    """
    clean = cfg.normalized()
    local_ep = _parse_local_endpoint(clean.base_url)
    if not clean.auto_manage_local or local_ep is None:
        yield
        return

    host, port = local_ep
    # Если сервер уже запущен (например, внешний Ollama или ручной llama-server) — не трогаем его.
    if _is_endpoint_alive(host, port, timeout=1.2):
        yield
        return

    exe = find_portable_llama_server()
    gguf = resolve_local_gguf_model(clean.model)
    if exe is None or gguf is None:
        yield
        return

    cmd = [
        str(exe),
        "-m",
        str(gguf),
        "--host",
        host,
        "--port",
        str(port),
        # --fit on автоматически размещает максимум слоёв на RTX 4070 GPU без риска CUDA OOM,
        # если часть VRAM занята браузером, IDE или Silero TTS.
        "--fit",
        "on",
        "--fit-ctx",
        "4096",
        "--fit-target",
        "512",
        "--flash-attn",
        "auto",
        "--reasoning-budget",
        "0",
        "--parallel",
        "1",
        "--no-webui",
    ]
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    logger.info("Запуск локального llama-server: модель=%s, порт=%d", gguf.name, port)
    proc = subprocess.Popen(
        cmd,
        cwd=str(exe.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creation_flags,
    )
    try:
        deadline = time.monotonic() + 75.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err_out = (proc.stderr.read() if proc.stderr else "").strip()[-400:]
                logger.error("Портативный llama-server упал с кодом %s: %s", proc.returncode, err_out)
                raise RuntimeError(
                    f"Портативный llama-server завершился с кодом {proc.returncode}: {err_out}"
                )
            if _is_endpoint_alive(host, port, timeout=1.0):
                ready = True
                logger.info("Портативный llama-server готов на %s:%d", host, port)
                break
            time.sleep(0.4)
        if not ready:
            logger.error("Таймаут запуска портативного llama-server (75 с)")
            raise RuntimeError("Превышено время ожидания запуска портативного llama-server (75 с).")
        yield
    finally:
        # Гарантированно останавливаем сервер и освобождаем VRAM/RAM для Silero и CosyVoice.
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=6.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
            logger.info("Портативный llama-server остановлен, VRAM освобождена")
        if proc.stderr:
            try:
                proc.stderr.close()
            except Exception:
                pass


def load_llm_director_config() -> LlmDirectorConfig:
    """Считывает настройки LLM-режиссёра из data/llm_director.json."""
    ensure_directories()
    if LLM_DIRECTOR_CONFIG_PATH.is_file():
        try:
            raw = json.loads(LLM_DIRECTOR_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                base = LlmDirectorConfig()
                for k, v in raw.items():
                    if hasattr(base, k):
                        setattr(base, k, v)
                return base.normalized()
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return LlmDirectorConfig()


def save_llm_director_config(cfg: LlmDirectorConfig) -> LlmDirectorConfig:
    """Сохраняет настройки LLM-режиссёра в data/llm_director.json."""
    ensure_directories()
    clean = cfg.normalized()
    LLM_DIRECTOR_CONFIG_PATH.write_text(
        json.dumps(asdict(clean), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return clean


def _build_headers(api_key: str) -> dict[str, str]:
    """Формирует HTTP-заголовки для OpenAI-совместимого запроса."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "reederFB-LlmDirector/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def test_llm_connection(cfg: LlmDirectorConfig) -> dict[str, Any]:
    """Проверяет доступность OpenAI-совместимого сервера или готовность портативного llama.cpp."""
    clean = cfg.normalized()
    models_url = f"{clean.base_url}/models"
    req = urllib.request.Request(models_url, headers=_build_headers(clean.api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=min(5, clean.timeout_sec)) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            raw_models = data.get("data", []) if isinstance(data, dict) else []
            model_ids = [
                str(item.get("id"))
                for item in raw_models
                if isinstance(item, dict) and item.get("id")
            ]
            # Для Google Gemini API убираем префикс 'models/' и ставим текстовые Flash-модели первыми.
            if "generativelanguage.googleapis.com" in clean.base_url:
                cleaned_ids = [mid[7:] if mid.startswith("models/") else mid for mid in model_ids]
                flash_text = [
                    mid for mid in cleaned_ids
                    if "flash" in mid.lower() and "tts" not in mid.lower() and "image" not in mid.lower() and "audio" not in mid.lower()
                ]
                other_text = [mid for mid in cleaned_ids if mid not in flash_text]
                model_ids = flash_text + other_text
            return {
                "ok": True,
                "models": model_ids[:40],
                "message": (
                    f"Соединение установлено ({len(model_ids)} моделей доступно)"
                    if model_ids
                    else "Соединение установлено"
                ),
            }
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        return {"ok": False, "models": [], "message": f"HTTP {exc.code}: {detail or exc.reason}"}
    except Exception as exc:
        # Если локальный порт пока выключен, но установлен портативный llama-server + GGUF — сообщаем о готовности к автозапуску.
        if clean.auto_manage_local and _parse_local_endpoint(clean.base_url) is not None:
            exe = find_portable_llama_server()
            ggufs = list_local_gguf_models()
            if exe is not None and ggufs:
                chosen = resolve_local_gguf_model(clean.model) or ggufs[0]
                return {
                    "ok": True,
                    "models": [m.name for m in ggufs],
                    "message": (
                        f"Портативный llama.cpp (CUDA) готов к автозапуску по требованию: "
                        f"{chosen.name} (VRAM освобождается сразу после разметки)"
                    ),
                }
        return {"ok": False, "models": [], "message": f"Не удалось подключиться к {models_url}: {exc}"}


def is_candidate_paragraph(
    p_obj: dict[str, Any],
    existing_segments: list[dict[str, Any]] | None,
    *,
    skip_neutral_prose: bool = True,
) -> bool:
    """Определяет, нужно ли отправлять абзац в LLM (пре-фильтр экономит ~60% токенов)."""
    text = str(p_obj.get("text") or "").strip()
    if not text:
        return False
    block_type = str(p_obj.get("block_type") or ("title" if p_obj.get("is_title") else "prose"))
    if block_type == "title":
        return False
    if not skip_neutral_prose:
        return True
    if existing_segments:
        return True
    if _DIALOGUE_MARK_RE.search(text):
        return True
    if _EMOTION_CUE_RE.search(text):
        return True
    return False


def extract_json_payload(raw_content: str) -> dict[str, Any]:
    """Устойчиво извлекает JSON-объект из ответа LLM (удаляя <think> и markdown-блоки)."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_content or "").strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Ищем первый сбалансированный JSON-объект от '{' до последней '}'.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            logger.warning("Не удалось распарсить JSON-ответ LLM (длина=%d симв.)", len(cleaned))
    return {"new_chars": [], "merge_chars": [], "updates": []}


def _call_chat_completion(
    cfg: LlmDirectorConfig,
    user_prompt: str,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Отправляет один компактный батч в /chat/completions с автоповторами при 503/429 и fallback-моделью."""
    url = f"{cfg.base_url}/chat/completions"
    is_gemini = "generativelanguage.googleapis.com" in cfg.base_url
    fallbacks = _GEMINI_FALLBACK_MODELS.get(cfg.model, ()) if is_gemini else ()

    def _send(body_dict: dict[str, Any]) -> str:
        raw = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers=_build_headers(cfg.api_key), method="POST")
        with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
            resp_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = resp_data.get("choices") or []
        if not choices:
            return "{}"
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "{}")

    use_response_format = True
    max_retries = len(_RETRY_DELAYS_SEC)
    content = "{}"

    for attempt in range(max_retries + 1):
        # При затяжной перегрузке основной модели Google (попытки >= 3) переключаемся на резервную Flash-модель.
        active_model = cfg.model
        if fallbacks and attempt >= 3:
            fb_idx = min(len(fallbacks) - 1, 0 if attempt <= 4 else 1)
            active_model = fallbacks[fb_idx]

        payload: dict[str, Any] = {
            "model": active_model,
            "temperature": cfg.temperature,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if use_response_format:
            payload["response_format"] = {"type": "json_object"}

        try:
            content = _send(payload)
            if on_status:
                on_status("")
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422) and use_response_format:
                # Некоторые OpenAI-совместимые прокси не поддерживают response_format — повторяем сразу без него.
                use_response_format = False
                try:
                    payload_plain = dict(payload)
                    payload_plain.pop("response_format", None)
                    content = _send(payload_plain)
                    if on_status:
                        on_status("")
                    break
                except urllib.error.HTTPError as inner_exc:
                    exc = inner_exc

            if (
                exc.code == 401
                and "openrouter.ai" in cfg.base_url
                and (cfg.api_key.startswith("AIza") or cfg.api_key.startswith("AQ."))
            ):
                raise RuntimeError(
                    "HTTP 401: Похоже, указан ключ Google Gemini API, а выбран сервер OpenRouter — "
                    "выберите пресет «Google Gemini API»."
                ) from exc

            if exc.code in _RETRYABLE_HTTP_CODES and attempt < max_retries:
                wait_s = _RETRY_DELAYS_SEC[attempt]
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                if retry_hdr:
                    try:
                        ra = float(retry_hdr)
                        if 1.0 <= ra <= 45.0:
                            wait_s = max(wait_s, ra)
                    except ValueError:
                        pass
                next_model = active_model
                if fallbacks and attempt + 1 >= 3:
                    next_fb_idx = min(len(fallbacks) - 1, 0 if attempt + 1 <= 4 else 1)
                    next_model = fallbacks[next_fb_idx]
                fb_note = f", пробуем {next_model}" if next_model != active_model else ""
                logger.warning(
                    "LLM HTTP %d на модели %s, повтор %d/%d через %.0f с%s",
                    exc.code,
                    active_model,
                    attempt + 1,
                    max_retries,
                    wait_s,
                    fb_note,
                )
                if on_status:
                    on_status(
                        f"Сервер временно перегружен (HTTP {exc.code}), повтор {attempt + 1}/{max_retries} "
                        f"через {wait_s:.0f} с{fb_note}..."
                    )
                time.sleep(wait_s)
                continue

            detail = exc.read().decode("utf-8", errors="replace")[:300]
            logger.error("LLM HTTP %d (%s): %s", exc.code, active_model, detail or exc.reason)
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries:
                wait_s = _RETRY_DELAYS_SEC[attempt]
                logger.warning(
                    "Сетевой сбой LLM (%s), повтор %d/%d через %.0f с",
                    exc,
                    attempt + 1,
                    max_retries,
                    wait_s,
                )
                if on_status:
                    on_status(
                        f"Временный сбой сети ({exc}), повтор {attempt + 1}/{max_retries} через {wait_s:.0f} с..."
                    )
                time.sleep(wait_s)
                continue
            logger.error("Сетевая ошибка LLM после %d попыток: %s", max_retries + 1, exc)
            raise RuntimeError(f"Сетевая ошибка LLM после {max_retries + 1} попыток: {exc}") from exc

    return extract_json_payload(content)


def _pick_free_speaker(gender: str, used_speakers: set[str], narrator_speaker: str) -> str:
    """Подбирает свободный русский голос Silero v5 по полу персонажа."""
    target_gender = gender if gender in ("female", "male") else "male"
    pool = [s["id"] for s in SILERO_SPEAKERS if s["gender"] == target_gender and s["id"] != narrator_speaker]
    if not pool:
        pool = [s["id"] for s in SILERO_SPEAKERS if s["id"] != narrator_speaker]
    for spk in pool:
        if spk not in used_speakers:
            return spk
    return pool[len(used_speakers) % len(pool)] if pool else narrator_speaker


def _recalc_script_stats(script: dict[str, Any]) -> None:
    """Пересчитывает replica_count и sample_line для всех персонажей после LLM-разметки."""
    counts: dict[str, int] = {}
    samples: dict[str, str] = {}
    assignments = script.get("assignments") or {}
    for segs in assignments.values():
        if not isinstance(segs, list):
            continue
        for seg in segs:
            if not isinstance(seg, dict):
                continue
            cid = str(seg.get("character_id") or "narrator")
            if cid == "narrator":
                continue
            counts[cid] = counts.get(cid, 0) + 1
            if cid not in samples:
                txt = str(seg.get("text") or "").strip()
                if len(txt) >= 6:
                    samples[cid] = txt[:140]

    for ch in script.get("characters") or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or "")
        ch["replica_count"] = counts.get(cid, 0)
        if not ch.get("sample_line") and cid in samples:
            ch["sample_line"] = samples[cid]


def annotate_drama_with_llm(
    *,
    book: dict[str, Any],
    script: dict[str, Any],
    cfg: LlmDirectorConfig,
    chapter_index: int | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_batch_saved: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Запускает поэтапную LLM-разметку ролей и эмоций для выбранной главы или всей книги.

    Возвращает обновлённый сценарий `AudioDramaScript` и статистику:
    `{candidates, skipped_prose, updated_segments, new_characters, batches}`.
    """
    clean_cfg = cfg.normalized()
    paragraphs: list[dict[str, Any]] = book.get("paragraphs") or []
    chapters: list[dict[str, Any]] = book.get("chapters") or []

    if chapter_index is not None:
        target_ch = next((c for c in chapters if c["index"] == chapter_index), None)
        if target_ch is None:
            raise ValueError("Указанная глава не найдена в книге.")
        start_p = int(target_ch["start_paragraph"])
        end_p = int(target_ch["end_paragraph"])
    else:
        start_p = 0
        end_p = len(paragraphs) - 1

    # Работаем с копией сценария, чтобы при обрыве не повредить сохранённые данные.
    next_script = json.loads(json.dumps(script, ensure_ascii=False))
    assignments: dict[str, list[dict[str, Any]]] = next_script.setdefault("assignments", {})
    characters: list[dict[str, Any]] = next_script.setdefault("characters", [])
    narrator_speaker = str(next_script.get("narrator_speaker") or "ru_ekaterina")
    narrator_rate = str(next_script.get("narrator_rate") or "medium")

    # 1. Пре-фильтр: отбираем только диалоговые и эмоционально значимые абзацы.
    candidates: list[int] = []
    skipped_prose = 0
    for idx in range(start_p, end_p + 1):
        p_obj = paragraphs[idx]
        existing = assignments.get(str(idx))
        if is_candidate_paragraph(p_obj, existing, skip_neutral_prose=clean_cfg.skip_neutral_prose):
            candidates.append(idx)
        else:
            skipped_prose += 1

    if not candidates:
        return next_script, {
            "candidates": 0,
            "skipped_prose": skipped_prose,
            "updated_segments": 0,
            "new_characters": 0,
            "batches": 0,
        }

    batches = [
        candidates[i : i + clean_cfg.batch_size]
        for i in range(0, len(candidates), clean_cfg.batch_size)
    ]
    updated_segments = 0
    new_characters = 0
    merged_characters = 0
    # Карта перенаправления ID, если два персонажа-дубля были слиты в процессе батчей.
    merged_redirect: dict[str, str] = {}

    def _resolve_char_id(raw_cid: str) -> str:
        cur = raw_cid
        seen_chain: set[str] = set()
        while cur in merged_redirect and cur not in seen_chain:
            seen_chain.add(cur)
            cur = merged_redirect[cur]
        return cur

    if on_progress:
        on_progress(
            {
                "done_batches": 0,
                "total_batches": len(batches),
                "skipped_prose": skipped_prose,
                "candidates": len(candidates),
                "updated_segments": 0,
            }
        )

    with managed_local_llama_server(clean_cfg):
        for b_idx, batch_indices in enumerate(batches):
            # Формируем компактный реестр известных персонажей для текущего батча.
            char_by_id: dict[str, dict[str, Any]] = {
                str(ch["id"]): ch for ch in characters if isinstance(ch, dict) and ch.get("id")
            }
            char_lines = ["narrator: Рассказчик (слова автора)"]
            for cid, ch in char_by_id.items():
                char_lines.append(f"{cid}: {ch.get('name', cid)} ({ch.get('gender', 'unknown')})")

            # Добавляем до 2 абзацев контекста перед первым кандидатом батча.
            prompt_lines: list[str] = [
                "Известные персонажи:",
                *char_lines,
                "",
                "Фрагменты для разметки:",
            ]
            first_p = batch_indices[0]
            for ctx_idx in range(max(start_p, first_p - 2), first_p):
                ctx_txt = str(paragraphs[ctx_idx].get("text") or "").strip()
                if ctx_txt:
                    prompt_lines.append(f"[ctx {ctx_idx}] {ctx_txt[:220]}")

            batch_set = set(batch_indices)
            for p_idx in batch_indices:
                # Если перед этим кандидатом есть разрыв, добавляем 1 ближайший контекстный абзац.
                prev_idx = p_idx - 1
                if prev_idx > first_p and prev_idx not in batch_set and prev_idx >= start_p:
                    prev_txt = str(paragraphs[prev_idx].get("text") or "").strip()
                    if prev_txt:
                        prompt_lines.append(f"[ctx {prev_idx}] {prev_txt[:200]}")

                key = str(p_idx)
                segs = assignments.get(key)
                if isinstance(segs, list) and segs:
                    for s_i, seg in enumerate(segs):
                        cid = str(seg.get("character_id") or "narrator")
                        kind = str(seg.get("kind") or ("narration" if cid == "narrator" else "speech"))
                        txt = str(seg.get("text") or "").strip()
                        prompt_lines.append(f"[{p_idx}.{s_i}|cur={cid}|kind={kind}] {txt}")
                else:
                    txt = str(paragraphs[p_idx].get("text") or "").strip()
                    prompt_lines.append(f"[{p_idx}.0|cur=narrator|kind=prose] {txt}")

            user_prompt = "\n".join(prompt_lines)
            resp = _call_chat_completion(
                clean_cfg,
                user_prompt,
                on_status=(lambda msg: on_progress({"status_detail": msg})) if on_progress else None,
            )

            # Регистрируем новых персонажей, если LLM их обнаружил (с защитой от дублей и мусорных не-имён).
            used_speakers = {str(ch.get("speaker") or "") for ch in characters}
            existing_names_norm = {
                str(ch.get("name") or "").strip().lower().replace("ё", "е")
                for ch in characters
                if isinstance(ch, dict)
            }
            for raw_ch in resp.get("new_chars") or []:
                if not isinstance(raw_ch, dict):
                    continue
                cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw_ch.get("id") or "").strip())
                cname = re.sub(r"\s+", " ", str(raw_ch.get("name") or "").strip())
                if not cid or cid == "narrator" or cid.startswith("char_episodic_") or not cname or cid in char_by_id:
                    continue
                if _is_invalid_llm_character_name(cname):
                    continue
                cname_norm = cname.lower().replace("ё", "е")
                # Не создаём нового персонажа, если в сценарии уже есть герой с таким же нормализованным именем.
                if cname_norm in existing_names_norm:
                    dup_ch = next(
                        (
                            c
                            for c in characters
                            if isinstance(c, dict)
                            and str(c.get("name") or "").strip().lower().replace("ё", "е") == cname_norm
                        ),
                        None,
                    )
                    if dup_ch is not None and dup_ch.get("id"):
                        merged_redirect[cid] = str(dup_ch["id"])
                    continue
                gender = str(raw_ch.get("gender") or "unknown").lower()
                if gender not in ("female", "male", "unknown"):
                    gender = "unknown"
                spk = _pick_free_speaker(gender, used_speakers, narrator_speaker)
                used_speakers.add(spk)
                new_char = {
                    "id": cid,
                    "name": cname,
                    "aliases": [],
                    "gender": gender,
                    "replica_count": 0,
                    "sample_line": "",
                    "speaker": spk,
                    "silero_rate": narrator_rate,
                    "color": _CHAR_COLORS[len(characters) % len(_CHAR_COLORS)],
                }
                characters.append(new_char)
                char_by_id[cid] = new_char
                existing_names_norm.add(cname_norm)
                new_characters += 1

            # Автоматическое слияние дублей персонажей (например, «Старик» -> «Валерьян»), если LLM их сопоставил.
            for raw_merge in resp.get("merge_chars") or []:
                if not isinstance(raw_merge, dict):
                    continue
                from_id = _resolve_char_id(str(raw_merge.get("from") or "").strip())
                into_id = _resolve_char_id(str(raw_merge.get("into") or "").strip())
                if not from_id or not into_id or from_id == into_id:
                    continue
                if from_id == "narrator" or into_id == "narrator":
                    continue
                # Запрещаем поглощать именованных персонажей внутрь эпизодических слотов char_episodic_*.
                if into_id.startswith("char_episodic_"):
                    logger.debug("Отклонено слияние %s -> %s (целевой ID является эпизодическим)", from_id, into_id)
                    continue
                from_ch = char_by_id.get(from_id)
                into_ch = char_by_id.get(into_id)
                if not from_ch or not into_ch:
                    continue
                # Если LLM перепутала направление и попыталась влить личное имя в общее ролевое прозвище
                # (например, «Валерьян» -> «Старик»), автоматически разворачиваем слияние в пользу личного имени.
                from_name = str(from_ch.get("name") or "").strip()
                into_name = str(into_ch.get("name") or "").strip()
                if (
                    not _is_generic_role_name(from_name)
                    and _is_generic_role_name(into_name)
                    and not from_id.startswith("char_episodic_")
                    and into_name.lower() != "главный герой (я)"
                ):
                    logger.info(
                        "Разворот слияния в пользу личного имени: %s (%s) <- %s (%s)",
                        from_name,
                        from_id,
                        into_name,
                        into_id,
                    )
                    from_id, into_id = into_id, from_id
                    from_ch, into_ch = into_ch, from_ch
                g_from = str(from_ch.get("gender") or "unknown").lower()
                g_into = str(into_ch.get("gender") or "unknown").lower()
                if g_from in ("male", "female") and g_into in ("male", "female") and g_from != g_into:
                    continue

                for segs_list in assignments.values():
                    if not isinstance(segs_list, list):
                        continue
                    for seg_obj in segs_list:
                        if isinstance(seg_obj, dict) and seg_obj.get("character_id") == from_id:
                            seg_obj["character_id"] = into_id

                into_aliases = list(into_ch.get("aliases") or [])
                for cand_alias in [from_ch.get("name"), *(from_ch.get("aliases") or [])]:
                    alias_str = str(cand_alias or "").strip()
                    if alias_str and alias_str != into_ch.get("name") and alias_str not in into_aliases:
                        into_aliases.append(alias_str)
                into_ch["aliases"] = into_aliases

                characters[:] = [c for c in characters if isinstance(c, dict) and c.get("id") != from_id]
                char_by_id.pop(from_id, None)
                merged_redirect[from_id] = into_id
                merged_characters += 1

            # Применяем обновления ролей и эмоций без изменения текста книги.
            for upd in resp.get("updates") or []:
                if not isinstance(upd, dict):
                    continue
                try:
                    p_idx = int(upd.get("p"))
                    seg_i = int(upd.get("i", 0))
                except (TypeError, ValueError):
                    continue
                if p_idx not in batch_set:
                    continue
                cid = _resolve_char_id(str(upd.get("c") or "narrator").strip())
                if cid != "narrator" and cid not in char_by_id:
                    continue
                emo = str(upd.get("e") or "neutral").strip().lower()
                if emo not in VALID_EMOTIONS:
                    emo = "neutral"

                key = str(p_idx)
                segs = assignments.get(key)
                if not isinstance(segs, list) or not segs:
                    # Если абзац ранее не был в assignments, добавляем только если роль != narrator или эмоция != neutral.
                    if cid == "narrator" and emo == "neutral":
                        continue
                    txt = str(paragraphs[p_idx].get("text") or "").strip()
                    if not txt:
                        continue
                    assignments[key] = [
                        {
                            "character_id": cid,
                            "text": txt,
                            "kind": "narration" if cid == "narrator" else "speech",
                            "emotion": emo,
                        }
                    ]
                    updated_segments += 1
                elif 0 <= seg_i < len(segs):
                    seg = segs[seg_i]
                    seg["character_id"] = cid
                    seg["kind"] = "narration" if cid == "narrator" else "speech"
                    seg["emotion"] = emo
                    updated_segments += 1

            next_script["llm_annotated_at"] = datetime.now().isoformat()
            next_script["llm_model"] = clean_cfg.model
            if on_batch_saved is not None:
                _recalc_script_stats(next_script)
                next_script["updated_at"] = datetime.now().isoformat()
                on_batch_saved(next_script)

            if on_progress:
                on_progress(
                    {
                        "done_batches": b_idx + 1,
                        "total_batches": len(batches),
                        "skipped_prose": skipped_prose,
                        "candidates": len(candidates),
                        "updated_segments": updated_segments,
                        "status_detail": "",
                    }
                )

            # Для облачных API выдерживаем мягкую паузу между батчами для снижения вероятности 429/503.
            if b_idx < len(batches) - 1 and _parse_local_endpoint(clean_cfg.base_url) is None:
                time.sleep(0.45)

    _recalc_script_stats(next_script)
    next_script["llm_annotated_at"] = datetime.now().isoformat()
    next_script["llm_model"] = clean_cfg.model
    next_script["updated_at"] = datetime.now().isoformat()
    logger.info(
        "LLM-аннотация завершена: батчей=%d, кандидатов=%d, пропущено_прозы=%d, обновлено=%d, новых_перс=%d, слияний=%d",
        len(batches),
        len(candidates),
        skipped_prose,
        updated_segments,
        new_characters,
        merged_characters,
    )
    return next_script, {
        "candidates": len(candidates),
        "skipped_prose": skipped_prose,
        "updated_segments": updated_segments,
        "new_characters": new_characters,
        "merged_characters": merged_characters,
        "batches": len(batches),
    }
