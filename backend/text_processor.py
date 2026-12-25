"""Модуль нормализации русского книжного текста и расстановки ударений для Silero v5 (MIT).

Адаптирован с учётом особенностей художественной литературы (диалоги, тире, кавычки, римские цифры глав, числа и аббревиатуры).
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from .config import DICTIONARY_PATH, SHARED_ANDROID_DICTIONARY_PATH, ensure_directories
from .homographs import shared_homographs
from .stress_dict import shared_stress_dict
from .surnames import shared_surnames

try:
    from num2words import num2words
except ImportError:  # pragma: no cover
    num2words = None

_ACCENTOR_LOCK = threading.Lock()
_ACCENTOR: Any = None
_ACCENTOR_FAILED = False
_HAS_SPEAKABLE_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]")
logger = logging.getLogger("reederfb.tts.text")

DEFAULT_DICTIONARY: dict[str, str] = {
    "АМК": "а эм ка",
    "АСУ": "а эс у",
    "КПП": "ка пэ пэ",
    "ИБП": "и бэ пэ",
    "ЦОД": "цод",
    "БД": "бэ дэ",
    "ПК": "пэ ка",
    "ПО": "пэ о",
    "ОС": "о эс",
    "ТЗ": "тэ зэ",
    "ЧП": "че пэ",
    "СМС": "эс эм эс",
    "т.д.": "так далее",
    "т.п.": "тому подобное",
    "т.е.": "то есть",
    "и т. д.": "и так далее",
    "и т. п.": "и тому подобное",
    "г.": "год",
}

TRANSLIT_MAP: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

ROMAN_MAP: dict[str, int] = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8,
    "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
    "XVI": 16, "XVII": 17, "XVIII": 18, "XIX": 19, "XX": 20,
}


def _get_accentor() -> Any:
    """Лениво загружает офлайн-акцентуатор silero-stress (MIT)."""
    global _ACCENTOR, _ACCENTOR_FAILED
    if _ACCENTOR is not None or _ACCENTOR_FAILED:
        return _ACCENTOR

    with _ACCENTOR_LOCK:
        if _ACCENTOR is not None or _ACCENTOR_FAILED:
            return _ACCENTOR
        try:
            import silero_stress

            _ACCENTOR = silero_stress.load_accentor()
        except Exception:
            _ACCENTOR_FAILED = True
            _ACCENTOR = None
            logger.warning(
                "Не удалось загрузить акцентуатор silero-stress, ударения будут проставляться только по словарям",
                exc_info=True,
            )
    return _ACCENTOR


def apply_russian_stress(text: str, use_shared_dict: bool = True) -> str:
    """Расставляет ударения («+» перед ударной гласной) с учётом фамилий, омографов и правок.

    Порядок обработки на Windows (согласован с Android):
    1. Общий словарь имён и фамилий с контекстным детектором регистра (models/ru_surnames.tsv).
    2. Общий контекстный слой омографов (models/ru_homographs.json: «его глаз+а» vs «нет гл+аза»).
    3. Пользовательские правки из редактора словаря (models/user_stress_overrides.tsv).
    4. Полный пакет silero-stress (включая контекстный homosolver для остальных омографов).
    """
    if not text.strip():
        return text

    prepared = text
    if use_shared_dict:
        prepared = shared_surnames.apply_to_text(prepared)
        prepared = shared_homographs.apply_to_text(prepared)
        prepared = shared_stress_dict.apply_user_overrides_to_text(prepared)

    accentor = _get_accentor()
    if accentor is None:
        return prepared
    try:
        return str(accentor(prepared))
    except Exception as exc:
        logger.warning("Ошибка расстановки ударений (%s): %s", type(exc).__name__, exc)
        return prepared


def load_dictionary(path: Path = DICTIONARY_PATH) -> dict[str, str]:
    """Загружает словарь произношения или создаёт базовый словарь."""
    ensure_directories()
    if not path.exists():
        save_dictionary(DEFAULT_DICTIONARY, path)
        return dict(DEFAULT_DICTIONARY)
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip()}
    except (OSError, json.JSONDecodeError):
        pass
    return dict(DEFAULT_DICTIONARY)


def save_dictionary(entries: dict[str, str], path: Path = DICTIONARY_PATH) -> dict[str, str]:
    """Сохраняет общий словарь произношения на диск (UTF-8) и зеркалирует его для Android."""
    ensure_directories()
    cleaned = {
        str(k).strip(): str(v).strip()
        for k, v in entries.items()
        if str(k).strip() and str(v).strip()
    }
    serialized = json.dumps(cleaned, ensure_ascii=False, indent=2)
    path.write_text(serialized, encoding="utf-8")

    # Зеркалируем общий словарь замен в веб-ассеты фронтенда для синхронизации с Android APK.
    if path == DICTIONARY_PATH and SHARED_ANDROID_DICTIONARY_PATH.parent.exists():
        SHARED_ANDROID_DICTIONARY_PATH.write_text(serialized, encoding="utf-8")

    return cleaned


def _replace_number_match(match: re.Match[str]) -> str:
    """Переводит арабское число в русское числительное."""
    token = match.group(0)
    if num2words is None:
        return token
    try:
        if "." in token or "," in token:
            return num2words(float(token.replace(",", ".")), lang="ru")
        return num2words(int(token), lang="ru")
    except (ValueError, OverflowError):
        return token


def _replace_roman_chapter(match: re.Match[str]) -> str:
    """Заменяет римский номер главы (например, 'Глава IV') на число для озвучки."""
    prefix = match.group(1)
    roman = match.group(2).upper()
    if roman in ROMAN_MAP:
        return f"{prefix} {ROMAN_MAP[roman]}"
    return match.group(0)


_HYPHEN_TOKEN_RE = re.compile(r"[А-Яа-яЁё+]+(?:-[А-Яа-яЁё+]+)+")
_VOWELS_RU = set("аоуыэиеяёюАОУЫЭИЕЯЁЮ")
_PO_FIXED_ADVERBS: dict[str, str] = {
    "моему": "пом+оему",
    "твоему": "потв+оему",
    "своему": "посв+оему",
    "нашему": "пон+ашему",
    "вашему": "пов+ашему",
}
_ENCLITIC_PARTICLES = {"то", "таки", "ка", "де", "с"}


def _clean_ru_letters(part: str) -> str:
    """Оставляет только русские буквы в нижнем регистре (без знака ударения '+')."""
    return part.replace("+", "").lower()


def _normalize_hyphenated_token(match: re.Match[str]) -> str:
    """Преобразует русское слово с дефисом в естественную для Silero v5 фонетическую форму.

    В модели Silero v5 (v5_cis_base) символ дефиса '-' кодируется как просодический разделитель
    и вызывает слышимый сбой/паузу внутри слова («что — то», «как — то»), а акцентуатор
    разбивает слово на независимые части с ложными двойными ударениями («п+о-моем+у»,
    «вс+ё-так+и», «+из-з+а»). Функция сливает клитики в единое фонетическое слово и убирает
    внутрисловные дефисы.
    """
    token = match.group(0)
    parts = [p for p in token.split("-") if p]
    if len(parts) < 2:
        return token.replace("-", "")

    cleans = [_clean_ru_letters(p) for p in parts]

    # 1. Протяжные междометия из одинаковых букв («А-а-а», «О-о-о», «М-м-м»).
    if all(len(c) == 1 and c == cleans[0] for c in cleans):
        first_ch = parts[0].replace("+", "")
        joined = "".join(p.replace("+", "") for p in parts)
        if first_ch in _VOWELS_RU:
            return f"+{joined}"
        return joined

    if len(parts) == 2:
        left, right = parts
        cl, cr = cleans

        # 2. Сложные безударные предлоги «из-за», «из-под».
        if cl == "из" and cr in ("за", "под"):
            return f"{left.replace('+', '')} {right.replace('+', '')}"

        # 3. Наречия «по-моему», «по-твоему», «по-своему», «по-нашему», «по-вашему».
        if cl == "по" and cr in _PO_FIXED_ADVERBS:
            fixed = _PO_FIXED_ADVERBS[cr]
            return fixed[0].upper() + fixed[1:] if left[0].isupper() else fixed

        # 4. Наречия с безударной приставкой «по-» («по-прежнему», «по-настоящему», «по-русски»).
        if cl == "по" and len(cr) >= 4:
            return f"{left.replace('+', '')}{right}"

        # 4b. Устойчивая частица «всё-таки» (в текстах без буквы «ё» пишется «все-таки»).
        if cl in ("все", "всё") and cr == "таки":
            return "Вс+ётаки" if left[0].isupper() else "вс+ётаки"

        # 5. Постпозитивные безударные частицы «-то», «-таки», «-ка», «-де», «-с».
        if cr in _ENCLITIC_PARTICLES:
            return f"{left}{right.replace('+', '')}"

        # 6. Неопределённые частицы «-нибудь», «-либо».
        if cr == "нибудь":
            vowel_cnt = sum(1 for ch in cl if ch in _VOWELS_RU)
            right_stressed = "ниб+удь" if right[0].islower() else "Ниб+удь"
            if vowel_cnt <= 1:
                return f"{left.replace('+', '')}{right_stressed}"
            return f"{left} {right_stressed}"
        if cr == "либо":
            return f"{left} {right.replace('+', '')}"

        # 7. Приставка «кое-» / «кой-» («кое-что», «кое-как», «кое-где»).
        if cl in ("кое", "кой"):
            return f"{left.replace('+', '')}{right}"

    # 8. Все остальные составные слова («кофе-машина», «темно-сером», «чуть-чуть», «семь-восемь»):
    # заменяем внутрисловный дефис пробелом, чтобы Silero не вставлял паузу тире.
    return " ".join(parts)


def _normalize_hyphenated_for_silero(text: str) -> str:
    """Убирает внутрисловные дефисы и исправляет ударения клитик после акцентуации."""
    if "-" not in text:
        return text
    return _HYPHEN_TOKEN_RE.sub(_normalize_hyphenated_token, text)


def normalize_book_text(
    text: str,
    dictionary: dict[str, str] | None = None,
    convert_numbers: bool = True,
    apply_stress: bool = True,
) -> str:
    """Готовит книжный абзац к плавному и естественному озвучиванию в Silero v5."""
    result = re.sub(r"\s+", " ", text.strip())
    if not result:
        return ""

    # Убираем типографские кавычки и лишние символы, оставляя нужную для интонации пунктуацию.
    result = result.replace("«", "").replace("»", "").replace("„", "").replace("“", "").replace("”", "")
    result = result.replace("*", "").replace("©", "").replace("®", "").replace("™", "")
    result = result.replace("№", " номер ")
    # Нормализуем любые варианты тире (слитные «слово—слово», «,—», « - ») в единое «— » с пробелами.
    result = re.sub(r"(?<=[А-Яа-яЁёA-Za-z0-9.,!?…;:])[—–](?=[А-Яа-яЁёA-Za-z0-9])", " — ", result)
    result = re.sub(r"(?<=[А-Яа-яЁёA-Za-z0-9.,!?…;:])[—–]\s+", " — ", result)
    result = re.sub(r"\s+[—–](?=[А-Яа-яЁёA-Za-z0-9])", " — ", result)
    result = re.sub(r"(^|\s)[–—-]\s+", r"\1— ", result)

    # Переводим римские номера глав («Глава IV» -> «Глава 4»).
    result = re.sub(
        r"\b(глава|часть|том|книга)\s+([IVX]{1,5})\b",
        _replace_roman_chapter,
        result,
        flags=re.IGNORECASE,
    )

    result = re.sub(r"(?<=[А-Яа-яЁёA-Za-z])[-–—](?=\d)", " ", result)
    result = re.sub(r"(?<=\d)[-–—](?=[А-Яа-яЁёA-Za-z])", " ", result)

    active_dict = dictionary if dictionary is not None else load_dictionary()
    for source in sorted(active_dict.keys(), key=len, reverse=True):
        replacement = active_dict[source]
        if not source:
            continue
        flags = 0 if source.isupper() else re.IGNORECASE
        pattern = re.compile(
            rf"(?<![А-Яа-яЁёA-Za-z0-9_]){re.escape(source)}(?![А-Яа-яЁёA-Za-z0-9_])",
            flags=flags,
        )
        result = pattern.sub(replacement, result)

    if convert_numbers:
        result = re.sub(r"\b\d+(?:[.,]\d+)?\b", _replace_number_match, result)

    result = re.sub(r"\s+", " ", result).strip()
    if not result or not _HAS_SPEAKABLE_RE.search(result):
        return ""
    if result[-1] not in ".!?…":
        result = f"{result}."

    if apply_stress:
        result = apply_russian_stress(result)

    # Приводим слова с дефисом («что-то», «как-то», «по-моему», «всё-таки», «из-за»)
    # к слитному/бездефисному виду, чтобы Silero v5 не вставлял паузу и не ломал ударение.
    result = _normalize_hyphenated_for_silero(result)

    return result


def slugify_filename(text: str, fallback: str = "chapter") -> str:
    """Формирует безопасное имя файла для Windows и Android из русского заголовка."""
    cleaned = text.replace("+", "").strip().lower()
    transliterated = "".join(TRANSLIT_MAP.get(ch, ch) for ch in cleaned)
    safe = re.sub(r"[^a-z0-9_-]+", "_", transliterated)
    safe = re.sub(r"_+", "_", safe).strip("_-")
    return safe[:64] if safe else fallback
