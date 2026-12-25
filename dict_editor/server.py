"""Отдельный локальный FastAPI-сервер приложения «Редактор словаря reederFB» (порт 8791).

Функциональность:
- просмотр, поиск, фильтрация, добавление, редактирование и удаление слов в общем
  словаре ударений и ёфикации ru_stress_dict.tsv (синхронизация Windows ↔ Android);
- редактирование общего словаря текстовых замен и аббревиатур data/dictionary.json
  с автоматическим зеркалированием в веб-ассеты Android;
- расчёт транскрипции (формат Silero, диакритическое ударение, слоги, русская
  орфоэпическая транскрипция и МФА/IPA) в реальном времени;
- сравнение со встроенной нейросетью silero-stress и разбор произвольных фраз по словам;
- мгновенное воспроизведение любого слова или фразы голосами Silero TTS v5 (MIT).
"""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.audio_utils import encode_wav_bytes, postprocess_audio
from backend.book_names_scanner import scan_book_paragraphs
from backend.config import (
    DICT_EDITOR_DIST_DIR,
    LIBRARY_PATH,
    PARSED_BOOKS_DIR,
    SILERO_SPEAKERS,
    ensure_directories,
    load_settings,
)
from backend.fb2_parser import parse_book_bytes
from backend.homographs import shared_homographs
from backend.phonetics import transcribe_phrase, transcribe_word
from backend.stress_dict import format_word_with_stress, shared_stress_dict
from backend.surnames import (
    SurnameEntry,
    generate_inflections,
    shared_surnames,
    validate_surname,
)
from backend.text_processor import (
    apply_russian_stress,
    load_dictionary,
    normalize_book_text,
    save_dictionary,
)
from backend.tts_engine import SileroBookEngine

ensure_directories()

app = FastAPI(title="reederFB — Редактор общего словаря ударений и транскрипции")
# Разрешаем локальный CORS для режима разработки Angular CLI (порт 4201 / 4200).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _disable_html_cache(request: Any, call_next: Any) -> Any:
    """Отключает кэширование index.html, чтобы после пересборки Angular сразу загружался новый бандл."""
    response = await call_next(request)
    ct = response.headers.get("content-type", "")
    if "text/html" in ct:
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response

engine = SileroBookEngine(cache_capacity=64)
_WORD_RE = re.compile(r"[А-Яа-яЁё+\-]+")
_CLEAN_RE = re.compile(r"[^а-яё]")


# ==============================================================================
# Pydantic-модели запросов API редактора словаря
# ==============================================================================


class StressEntryPayload(BaseModel):
    """Тело запроса на предпросмотр или сохранение слова в ru_stress_dict.tsv."""

    word: str
    stress_pos: int
    yo_pos: int = -1
    eh_positions: list[int] = []


class SpeakPreviewRequest(BaseModel):
    """Запрос на озвучку слова или фразы в редакторе словаря."""

    text: str
    speaker: str = "ru_ekaterina"
    silero_rate: str = "medium"
    silero_pitch: str = "medium"
    sample_rate: int = 48000
    # Если direct=True — переданный текст уже содержит нужные «+» и «ё», озвучиваем без перезаписи.
    direct: bool = True


class AnalyzePhraseRequest(BaseModel):
    """Запрос на пословный анализ фразы с транскрипцией и источником ударений."""

    text: str
    convert_numbers: bool = True


class PronunciationDictRequest(BaseModel):
    """Обновление общего словаря текстовых замен (data/dictionary.json)."""

    entries: dict[str, str]


class HomographRulePayload(BaseModel):
    """Одно контекстное правило разрешения омографа."""

    stressed: str
    prev_words: list[str] = []
    prev_suffixes: list[str] = []
    prev_exclude: list[str] = []
    next_words: list[str] = []
    next_suffixes: list[str] = []
    next_exclude: list[str] = []


class HomographEntryPayload(BaseModel):
    """Запись омографа для сохранения в общий ru_homographs.json (Windows + Android)."""

    word: str
    default: str
    description: str = ""
    rules: list[HomographRulePayload] = []


class SurnameEntryPayload(BaseModel):
    """Запись фамилии/имени для предпросмотра или сохранения в ru_surnames.tsv."""

    lemma: str
    stress_pos: int
    yo_pos: int = -1
    declension: str = "ov"
    case_mode: str = "any"
    eh_positions: list[int] = []


def _serialize_surname(entry: SurnameEntry, include_forms: bool = False) -> dict[str, Any]:
    """Формирует карточку фамилии с транскрипцией и (опционально) всеми падежами."""
    silero_base = format_word_with_stress(entry.lemma, entry.stress_pos, entry.yo_pos, entry.eh_positions)
    tr = transcribe_word(silero_base)
    forms_map = generate_inflections(entry)
    result: dict[str, Any] = {
        "lemma": entry.lemma,
        "stress_pos": entry.stress_pos,
        "yo_pos": entry.yo_pos,
        "eh_positions": list(entry.eh_positions),
        "declension": entry.declension,
        "case_mode": entry.case_mode,
        "tsv_line": entry.to_tsv_line(),
        "silero": tr["silero"],
        "accented": tr["accented"],
        "phonetic_ru": tr["phonetic_ru"],
        "ipa": tr["ipa"],
        "forms_count": len(forms_map),
    }
    if include_forms:
        inflections: list[dict[str, str]] = []
        seen_silero: set[str] = set()
        for plain, silero_f in forms_map.items():
            if silero_f in seen_silero:
                continue
            seen_silero.add(silero_f)
            f_tr = transcribe_word(silero_f)
            inflections.append(
                {
                    "plain": plain,
                    "silero": f_tr["silero"],
                    "accented": f_tr["accented"],
                    "phonetic_ru": f_tr["phonetic_ru"],
                    "ipa": f_tr["ipa"],
                }
            )
        result["inflections"] = inflections
    return result


def _serialize_homograph(item: dict[str, Any]) -> dict[str, Any]:
    """Дополняет запись омографа транскрипциями варианта по умолчанию и всех правил."""
    def_tr = transcribe_word(item["default"])
    rules_out: list[dict[str, Any]] = []
    for r in item.get("rules", []):
        r_tr = transcribe_word(r["stressed"])
        rules_out.append(
            {
                **r,
                "accented": r_tr["accented"],
                "phonetic_ru": r_tr["phonetic_ru"],
                "ipa": r_tr["ipa"],
            }
        )
    return {
        "word": item["word"],
        "default": item["default"],
        "default_accented": def_tr["accented"],
        "default_phonetic_ru": def_tr["phonetic_ru"],
        "default_ipa": def_tr["ipa"],
        "description": item.get("description", ""),
        "rules": rules_out,
    }


def _serialize_stress_entry(
    word: str,
    stress_pos: int,
    yo_pos: int,
    eh_positions: tuple[int, ...] | list[int] = (),
) -> dict[str, Any]:
    """Формирует полную карточку слова с TSV-строкой и всеми видами транскрипции."""
    eh_list = sorted(set(int(i) for i in eh_positions if int(i) >= 0))
    silero_form = format_word_with_stress(word, stress_pos, yo_pos, eh_list)
    tr = transcribe_word(silero_form)
    tsv_line = (
        f"{word}\t{stress_pos}\t{yo_pos}\t{','.join(str(i) for i in eh_list)}"
        if eh_list
        else f"{word}\t{stress_pos}\t{yo_pos}"
    )
    return {
        "word": word,
        "stress_pos": stress_pos,
        "yo_pos": yo_pos,
        "eh_positions": eh_list,
        "tsv_line": tsv_line,
        "silero": tr["silero"],
        "accented": tr["accented"],
        "syllables": tr["syllables"],
        "phonetic_ru": tr["phonetic_ru"],
        "ipa": tr["ipa"],
    }


# ==============================================================================
# Информация о системе и синхронизации
# ==============================================================================


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    """Возвращает состояние движка Silero, список дикторов и статистику общих словарей."""
    pron_dict = load_dictionary()
    return {
        "engine": engine.get_status(),
        "speakers": SILERO_SPEAKERS,
        "stress_stats": shared_stress_dict.get_stats(),
        "homographs_stats": shared_homographs.get_stats(),
        "surnames_stats": shared_surnames.get_stats(),
        "pronunciation_count": len(pron_dict),
    }


@app.post("/api/sync")
def api_sync_dictionaries() -> dict[str, Any]:
    """Принудительно синхронизирует все общие словари (TSV, омографы, фамилии и JSON) в Android."""
    tsv_ok = shared_stress_dict.sync_to_android()
    homo_ok = shared_homographs.sync_to_android()
    surn_ok = shared_surnames.sync_to_android()
    # Повторное сохранение словаря замен обновляет зеркало frontend/public/shared-dictionary.json.
    save_dictionary(load_dictionary())
    return {
        "ok": tsv_ok and homo_ok and surn_ok,
        "stress_stats": shared_stress_dict.get_stats(),
        "homographs_stats": shared_homographs.get_stats(),
        "surnames_stats": shared_surnames.get_stats(),
    }


# ==============================================================================
# Эндпоинты общего словаря ударений и ёфикации (ru_stress_dict.tsv)
# ==============================================================================


@app.get("/api/stress-dict")
def api_list_stress_dict(
    q: str = Query(default="", description="Поисковая подстрока или слово"),
    filter_mode: str = Query(default="all", alias="filter", pattern="^(all|yo|no_yo|eh)$"),
    exact: bool = Query(default=False),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=60, ge=1, le=200),
) -> dict[str, Any]:
    """Возвращает страницу слов из общего словаря с готовыми транскрипциями."""
    entries, total = shared_stress_dict.search_entries(
        query=q,
        filter_mode=filter_mode,
        exact=exact,
        page=page,
        page_size=page_size,
    )
    return {
        "items": [_serialize_stress_entry(e.word, e.stress_pos, e.yo_pos, e.eh_positions) for e in entries],
        "total": total,
        "page": page,
        "page_size": page_size,
        "stats": shared_stress_dict.get_stats(),
    }


@app.get("/api/stress-dict/entry/{word}")
def api_get_stress_entry(word: str) -> dict[str, Any]:
    """Возвращает детальную карточку слова и сравнение с чистой нейросетью silero-stress."""
    clean = word.strip().lower()
    if not clean:
        raise HTTPException(status_code=400, detail="Слово не указано.")

    entry = shared_stress_dict.get_entry(clean)
    # Получаем эталонное предсказание нейросети без нашего словаря для сравнения.
    neural_silero = apply_russian_stress(clean, use_shared_dict=False).strip()
    neural_tr = transcribe_word(neural_silero)

    return {
        "exists": entry is not None,
        "entry": _serialize_stress_entry(entry.word, entry.stress_pos, entry.yo_pos, entry.eh_positions)
        if entry is not None
        else None,
        "neural_suggestion": {
            "silero": neural_tr["silero"],
            "accented": neural_tr["accented"],
            "phonetic_ru": neural_tr["phonetic_ru"],
            "ipa": neural_tr["ipa"],
        },
    }


@app.post("/api/stress-dict/preview")
def api_preview_stress_entry(req: StressEntryPayload) -> dict[str, Any]:
    """Мгновенно рассчитывает все виды транскрипции для выбранных позиций ударения, «ё» и «э»."""
    clean = req.word.strip().lower()
    if not clean:
        raise HTTPException(status_code=400, detail="Введите слово для предпросмотра.")
    return _serialize_stress_entry(clean, req.stress_pos, req.yo_pos, req.eh_positions)


@app.put("/api/stress-dict/entry")
def api_upsert_stress_entry(req: StressEntryPayload) -> dict[str, Any]:
    """Добавляет или обновляет слово в общем словаре ru_stress_dict.tsv (Windows + Android)."""
    try:
        saved, created = shared_stress_dict.upsert_entry(
            req.word, req.stress_pos, req.yo_pos, req.eh_positions
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "ok": True,
        "created": created,
        "entry": _serialize_stress_entry(saved.word, saved.stress_pos, saved.yo_pos, saved.eh_positions),
        "stats": shared_stress_dict.get_stats(),
    }


@app.delete("/api/stress-dict/entry/{word}")
def api_delete_stress_entry(word: str) -> dict[str, Any]:
    """Удаляет слово из общего словаря ru_stress_dict.tsv (Windows + Android)."""
    deleted = shared_stress_dict.delete_entry(word)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Слово «{word}» не найдено в словаре.")
    return {
        "ok": True,
        "deleted": word.strip().lower(),
        "stats": shared_stress_dict.get_stats(),
    }


# ==============================================================================
# Пословный анализ фразы и озвучка через Silero v5
# ==============================================================================


@app.post("/api/analyze")
def api_analyze_phrase(req: AnalyzePhraseRequest) -> dict[str, Any]:
    """Прогоняет фразу через общий конвейер нормализации и показывает источник каждого слова."""
    raw = req.text.strip()
    if not raw:
        return {
            "silero": "",
            "accented": "",
            "phonetic_ru": "",
            "ipa": "",
            "tokens": [],
        }

    pron_dict = load_dictionary()
    normalized = normalize_book_text(
        raw,
        dictionary=pron_dict,
        convert_numbers=req.convert_numbers,
        apply_stress=True,
    )
    phrase_tr = transcribe_phrase(normalized)

    # Разбираем итоговую фразу на слова и определяем, какие из них взяты из общего TSV-словаря.
    tokens: list[dict[str, Any]] = []
    for match in _WORD_RE.finditer(normalized):
        token = match.group(0)
        clean = _CLEAN_RE.sub("", token.lower())
        if not clean:
            continue
        # Для проверки вхождения в словарь ищем как оригинальную форму, так и варианты с «ё»/«э» -> «е».
        surn_hit = shared_surnames.lookup_form(clean)
        if surn_hit is None and "э" in clean:
            surn_hit = shared_surnames.lookup_form(clean.replace("э", "е"))
        homo_entry = shared_homographs.get(clean)
        dict_entry = shared_stress_dict.get_entry(clean)
        if dict_entry is None and ("ё" in clean or "э" in clean):
            dict_entry = shared_stress_dict.get_entry(clean.replace("ё", "е").replace("э", "е"))
        tr = transcribe_word(token)
        tokens.append(
            {
                "clean": dict_entry.word if dict_entry else clean,
                "silero": tr["silero"],
                "accented": tr["accented"],
                "phonetic_ru": tr["phonetic_ru"],
                "ipa": tr["ipa"],
                "in_surnames": surn_hit is not None,
                "surname_lemma": surn_hit[2] if surn_hit else None,
                "in_homographs": homo_entry is not None,
                "in_stress_dict": dict_entry is not None,
                "stress_pos": dict_entry.stress_pos if dict_entry else -1,
                "yo_pos": dict_entry.yo_pos if dict_entry else -1,
                "eh_positions": list(dict_entry.eh_positions) if dict_entry else [],
            }
        )

    return {
        **phrase_tr,
        "tokens": tokens,
    }


@app.post("/api/speak")
def api_speak_preview(req: SpeakPreviewRequest) -> Response:
    """Озвучивает слово или фразу через локальный Silero v5 (MIT) и отдаёт WAV-аудио."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустой текст для озвучивания.")

    if req.direct:
        # Озвучиваем точную разметку редактора (с уже проставленными «+» и «ё»), добавляя точку.
        spoken_text = text.lower()
        if spoken_text[-1] not in ".!?…":
            spoken_text += "."
    else:
        spoken_text = normalize_book_text(
            text,
            dictionary=load_dictionary(),
            convert_numbers=True,
            apply_stress=True,
        )
        if not spoken_text:
            raise HTTPException(status_code=400, detail="После нормализации текст оказался пустым.")

    try:
        cfg = load_settings()
        raw_wav, orig_sr, _ = engine.synthesize_raw(
            text=spoken_text,
            speaker=req.speaker,
            silero_rate=req.silero_rate,
            silero_pitch=req.silero_pitch,
            requested_sr=req.sample_rate,
            comma_pause_ms=cfg.comma_pause_ms,
            dash_pause_ms=cfg.dash_pause_ms,
            exclamation_pause_ms=cfg.exclamation_pause_ms,
            semicolon_pause_ms=cfg.semicolon_pause_ms,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка синтеза Silero: {exc}") from exc

    processed, final_sr = postprocess_audio(
        raw_wav,
        orig_sr=orig_sr,
        target_sr=req.sample_rate,
        dsp=None,
    )
    wav_bytes = encode_wav_bytes(processed, final_sr)
    return Response(content=wav_bytes, media_type="audio/wav")


# ==============================================================================
# Эндпоинты общего словаря текстовых замен и аббревиатур (data/dictionary.json)
# ==============================================================================


@app.get("/api/pronunciation-dict")
def api_get_pronunciation_dict() -> dict[str, Any]:
    """Возвращает записи общего словаря замен вместе с предпросмотром их транскрипции."""
    raw_dict = load_dictionary()
    items: list[dict[str, str]] = []
    for source, replacement in raw_dict.items():
        stressed = apply_russian_stress(replacement)
        tr = transcribe_phrase(stressed)
        items.append(
            {
                "source": source,
                "replacement": replacement,
                "silero": tr["silero"],
                "accented": tr["accented"],
                "phonetic_ru": tr["phonetic_ru"],
                "ipa": tr["ipa"],
            }
        )
    return {"entries": raw_dict, "items": items}


@app.put("/api/pronunciation-dict")
def api_save_pronunciation_dict(req: PronunciationDictRequest) -> dict[str, Any]:
    """Сохраняет общий словарь текстовых замен (Windows + зеркало для Android)."""
    saved = save_dictionary(req.entries)
    return {"ok": True, "entries": saved, "count": len(saved)}


# ==============================================================================
# Эндпоинты общего контекстного словаря омографов (ru_homographs.json)
# ==============================================================================


@app.get("/api/homographs")
def api_list_homographs() -> dict[str, Any]:
    """Возвращает все контекстные омографы с транскрипциями всех вариантов."""
    items = [_serialize_homograph(item) for item in shared_homographs.list_all()]
    return {
        "items": items,
        "stats": shared_homographs.get_stats(),
    }


@app.put("/api/homographs")
def api_upsert_homograph(req: HomographEntryPayload) -> dict[str, Any]:
    """Добавляет или обновляет омограф в общем ru_homographs.json (Windows + Android)."""
    try:
        saved, created = shared_homographs.upsert(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "created": created,
        "item": _serialize_homograph(saved),
        "stats": shared_homographs.get_stats(),
    }


@app.delete("/api/homographs/{word}")
def api_delete_homograph(word: str) -> dict[str, Any]:
    """Удаляет омограф из общего ru_homographs.json (Windows + Android)."""
    deleted = shared_homographs.delete(word)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Омограф «{word}» не найден.")
    return {
        "ok": True,
        "deleted": word.strip().lower(),
        "stats": shared_homographs.get_stats(),
    }


# ==============================================================================
# Эндпоинты общего словаря имён и фамилий с автосклонением (ru_surnames.tsv)
# ==============================================================================


@app.get("/api/surnames")
def api_list_surnames(q: str = Query(default="")) -> dict[str, Any]:
    """Возвращает записи общего словаря имён и фамилий (с поиском по лемме)."""
    entries = shared_surnames.list_all(query=q)
    return {
        "items": [_serialize_surname(e, include_forms=False) for e in entries],
        "stats": shared_surnames.get_stats(),
    }


@app.post("/api/surnames/preview")
def api_preview_surname(req: SurnameEntryPayload) -> dict[str, Any]:
    """Возвращает живой предпросмотр всех автоматически сгенерированных падежных форм."""
    try:
        entry = validate_surname(
            lemma=req.lemma,
            stress_pos=req.stress_pos,
            yo_pos=req.yo_pos,
            declension=req.declension,
            case_mode=req.case_mode,
            eh_positions=req.eh_positions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _serialize_surname(entry, include_forms=True)


@app.put("/api/surnames")
def api_upsert_surname(req: SurnameEntryPayload) -> dict[str, Any]:
    """Добавляет или обновляет фамилию/имя в общем ru_surnames.tsv (Windows + Android)."""
    try:
        saved, created = shared_surnames.upsert(
            lemma=req.lemma,
            stress_pos=req.stress_pos,
            yo_pos=req.yo_pos,
            declension=req.declension,
            case_mode=req.case_mode,
            eh_positions=req.eh_positions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "created": created,
        "item": _serialize_surname(saved, include_forms=True),
        "stats": shared_surnames.get_stats(),
    }


@app.delete("/api/surnames/{lemma}")
def api_delete_surname(lemma: str) -> dict[str, Any]:
    """Удаляет фамилию/имя из общего ru_surnames.tsv (Windows + Android)."""
    deleted = shared_surnames.delete(lemma)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Фамилия «{lemma}» не найдена.")
    return {
        "ok": True,
        "deleted": lemma.strip().lower(),
        "stats": shared_surnames.get_stats(),
    }


# ==============================================================================
# Эндпоинты автосканера персонажей и фамилий книги (.fb2 / .fb2.zip / .txt)
# ==============================================================================


@app.get("/api/scanner/library")
def api_scanner_library() -> dict[str, Any]:
    """Возвращает список книг, уже загруженных в библиотеку reederFB."""
    if not LIBRARY_PATH.is_file():
        return {"books": []}
    try:
        items = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return {"books": []}
        return {
            "books": [
                {
                    "id": b.get("id", ""),
                    "title": b.get("title", "Без названия"),
                    "author": b.get("author", ""),
                    "paragraph_count": b.get("paragraph_count", 0),
                }
                for b in items
                if b.get("id")
            ]
        }
    except (OSError, json.JSONDecodeError):
        return {"books": []}


@app.post("/api/scanner/book/{book_id}")
def api_scan_library_book(
    book_id: str,
    min_count: int = Query(default=2, ge=1, le=20),
) -> dict[str, Any]:
    """Сканирует уже разобранную книгу из библиотеки reederFB на имена и фамилии."""
    book_file = PARSED_BOOKS_DIR / f"{book_id}.json"
    if not book_file.is_file():
        raise HTTPException(status_code=404, detail="Книга не найдена в библиотеке.")
    data = json.loads(book_file.read_text(encoding="utf-8"))
    paragraphs = [p.get("text", "") for p in data.get("paragraphs", []) if isinstance(p, dict)]
    result = scan_book_paragraphs(paragraphs, min_count=min_count)
    return {
        "book_title": data.get("title", "Книга"),
        "author": data.get("author", ""),
        **result,
    }


@app.post("/api/scanner/upload")
async def api_scan_uploaded_book(
    file: UploadFile = File(...),
    min_count: int = Query(default=2, ge=1, le=20),
) -> dict[str, Any]:
    """Принимает файл книги (.fb2, .fb2.zip, .txt) и извлекает имена и фамилии персонажей."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Файл книги не выбран.")
    raw = await file.read()
    try:
        parsed = parse_book_bytes(raw, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка разбора файла: {exc}") from exc

    paragraphs = [p.text for p in parsed.paragraphs]
    result = scan_book_paragraphs(paragraphs, min_count=min_count)
    return {
        "book_title": parsed.title,
        "author": parsed.author,
        **result,
    }


# Подключаем собранное Angular 21 приложение редактора словаря, если оно скомпилировано.
if DICT_EDITOR_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DICT_EDITOR_DIST_DIR), html=True), name="dict_editor")
