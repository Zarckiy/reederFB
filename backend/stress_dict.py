"""Общий менеджер словаря ударений и ёфикации (ru_stress_dict.tsv) для Windows и Android.

Обеспечивает:
- единый источник правды (models/ru_stress_dict.tsv) с автоматической синхронизацией
  в Android assets (frontend/android/app/src/main/assets/models/ru_stress_dict.tsv);
- потокобезопасное кэширование с автоперезагрузкой при изменении файла на диске (mtime),
  благодаря чему Windows-читалка мгновенно подхватывает правки из редактора словаря;
- точное соответствие алгоритму применения ударений и буквы «ё» в RussianStressHelper.java.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ANDROID_STRESS_DICT_PATH, STRESS_DICT_PATH, USER_STRESS_OVERRIDES_PATH

# Гласные русского языка (в нижнем регистре), допустимые для постановки ударения.
RUSSIAN_VOWELS = "аоуыэиеяёю"
# Регулярное выражение для выделения русских слов (включая дефисные и уже с «+»).
_WORD_TOKEN_RE = re.compile(r"[А-Яа-яЁё+\-]+")
_CLEAN_WORD_RE = re.compile(r"[^а-яё]")


def parse_eh_positions(raw: Any) -> tuple[int, ...]:
    """Разбирает список индексов замены «е» -> «э» из строки TSV («1,3») или коллекции чисел."""
    if raw is None or raw == "" or raw == "-1":
        return ()
    items: list[int] = []
    if isinstance(raw, str):
        for chunk in raw.split(","):
            s = chunk.strip()
            if not s or s == "-1":
                continue
            try:
                idx = int(s)
                if idx >= 0:
                    items.append(idx)
            except ValueError:
                continue
    elif isinstance(raw, (list, tuple, set)):
        for val in raw:
            try:
                idx = int(val)
                if idx >= 0:
                    items.append(idx)
            except (TypeError, ValueError):
                continue
    return tuple(sorted(set(items)))


@dataclass(frozen=True)
class StressEntry:
    """Одна запись общего словаря ударений, ёфикации и замены «е» -> «э».

    Поля полностью совпадают со структурой строки TSV:
    слово<TAB>stress_pos<TAB>yo_pos[<TAB>eh_positions]
    """

    word: str
    stress_pos: int
    yo_pos: int = -1
    eh_positions: tuple[int, ...] = ()

    def to_tsv_line(self) -> str:
        """Сериализует запись в каноническую строку формата TSV (4-я колонка пишется только при наличии «э»)."""
        if self.eh_positions:
            eh_col = ",".join(str(i) for i in self.eh_positions)
            return f"{self.word}\t{self.stress_pos}\t{self.yo_pos}\t{eh_col}"
        return f"{self.word}\t{self.stress_pos}\t{self.yo_pos}"


def format_word_with_stress(
    word: str,
    stress_pos: int,
    yo_pos: int = -1,
    eh_positions: tuple[int, ...] | list[int] = (),
) -> str:
    """Применяет индексы eh_positions («е» -> «э»), yo_pos («е» -> «ё») и stress_pos («+»).

    Порядок операций критически важен и совпадает с Android-клиентом:
    1. Для всех допустимых индексов из eh_positions заменяем букву «е» на «э» (твёрдый согласный).
    2. Если yo_pos указывает на букву «е» внутри слова, заменяем её на «ё».
    3. Если stress_pos указывает на допустимый индекс внутри слова, вставляем «+»
       непосредственно перед этим символом.
    """
    chars = list(word)
    n = len(chars)
    for pos in eh_positions:
        if 0 <= pos < n and chars[pos] == "е":
            chars[pos] = "э"
    if 0 <= yo_pos < n and chars[yo_pos] == "е":
        chars[yo_pos] = "ё"
    result = "".join(chars)
    if 0 <= stress_pos < len(result):
        result = result[:stress_pos] + "+" + result[stress_pos:]
    return result


def validate_entry(
    word: str,
    stress_pos: int,
    yo_pos: int,
    eh_positions: tuple[int, ...] | list[int] = (),
) -> StressEntry:
    """Проверяет и нормализует входные данные записи словаря перед сохранением."""
    clean_word = word.strip().lower()
    if not clean_word:
        raise ValueError("Слово не может быть пустым.")
    if "\t" in clean_word or "\n" in clean_word or "\r" in clean_word:
        raise ValueError("Слово не должно содержать табуляции или переносы строк.")
    if not re.fullmatch(r"[а-яё]+", clean_word):
        raise ValueError("Слово должно состоять только из русских букв (а-я, ё) без пробелов.")

    if stress_pos < -1 or stress_pos >= len(clean_word):
        raise ValueError(f"Индекс ударения ({stress_pos}) выходит за пределы слова «{clean_word}».")
    if stress_pos >= 0 and clean_word[stress_pos] not in RUSSIAN_VOWELS:
        raise ValueError(
            f"Символ на позиции {stress_pos} («{clean_word[stress_pos]}») не является гласной."
        )

    if yo_pos < -1 or yo_pos >= len(clean_word):
        raise ValueError(f"Индекс буквы «ё» ({yo_pos}) выходит за пределы слова «{clean_word}».")
    if yo_pos >= 0 and clean_word[yo_pos] not in ("е", "ё"):
        raise ValueError(
            f"Для замены на «ё» на позиции {yo_pos} должна стоять буква «е», а не «{clean_word[yo_pos]}»."
        )

    parsed_eh = parse_eh_positions(eh_positions)
    cleaned_eh: list[int] = []
    for pos in parsed_eh:
        if pos < 0 or pos >= len(clean_word):
            raise ValueError(f"Индекс замены «е» -> «э» ({pos}) выходит за пределы слова «{clean_word}».")
        if clean_word[pos] not in ("е", "э"):
            raise ValueError(
                f"Для замены на «э» на позиции {pos} должна стоять буква «е», а не «{clean_word[pos]}»."
            )
        if pos == yo_pos:
            raise ValueError(f"Позиция {pos} не может одновременно заменяться на «ё» и «э».")
        cleaned_eh.append(pos)

    return StressEntry(
        word=clean_word,
        stress_pos=int(stress_pos),
        yo_pos=int(yo_pos),
        eh_positions=tuple(cleaned_eh),
    )


def _file_sha256(path: Path) -> str | None:
    """Вычисляет SHA-256 файла для проверки синхронности Windows и Android копий."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SharedStressDictionary:
    """Потокобезопасное хранилище общего словаря ударений ru_stress_dict.tsv."""

    def __init__(
        self,
        primary_path: Path = STRESS_DICT_PATH,
        android_mirror_path: Path = ANDROID_STRESS_DICT_PATH,
        overrides_path: Path = USER_STRESS_OVERRIDES_PATH,
    ) -> None:
        self._primary_path = primary_path
        self._android_mirror_path = android_mirror_path
        self._overrides_path = overrides_path
        self._lock = threading.RLock()
        self._entries: dict[str, StressEntry] = {}
        self._loaded_mtime_ns: int = -1
        self._user_overrides: dict[str, StressEntry] = {}
        self._overrides_mtime_ns: int = -1

    def _ensure_source_exists(self) -> None:
        """Гарантирует наличие канонического файла, восстанавливая его из Android-копии при необходимости."""
        if not self._primary_path.is_file() and self._android_mirror_path.is_file():
            self._primary_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._android_mirror_path, self._primary_path)

    def _reload_if_needed(self) -> None:
        """Перечитывает TSV с диска, если файл обновился из другого процесса."""
        self._ensure_source_exists()
        if not self._primary_path.is_file():
            self._entries = {}
            self._loaded_mtime_ns = -1
            return

        stat = self._primary_path.stat()
        if stat.st_mtime_ns == self._loaded_mtime_ns and self._entries:
            return

        loaded: dict[str, StressEntry] = {}
        with self._primary_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                word = parts[0].strip()
                if not word:
                    continue
                try:
                    s_idx = int(parts[1].strip())
                    y_idx = int(parts[2].strip()) if len(parts) >= 3 else -1
                    eh_pos = parse_eh_positions(parts[3]) if len(parts) >= 4 else ()
                except ValueError:
                    continue
                loaded[word] = StressEntry(word=word, stress_pos=s_idx, yo_pos=y_idx, eh_positions=eh_pos)

        self._entries = loaded
        self._loaded_mtime_ns = stat.st_mtime_ns

    def _reload_overrides_if_needed(self) -> None:
        """Перечитывает слой пользовательских правок (user_stress_overrides.tsv) для Windows."""
        if not self._overrides_path.is_file():
            self._user_overrides = {}
            self._overrides_mtime_ns = -1
            return

        stat = self._overrides_path.stat()
        if stat.st_mtime_ns == self._overrides_mtime_ns:
            return

        loaded: dict[str, StressEntry] = {}
        with self._overrides_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                word = parts[0].strip()
                if not word:
                    continue
                try:
                    s_idx = int(parts[1].strip())
                    y_idx = int(parts[2].strip()) if len(parts) >= 3 else -1
                    eh_pos = parse_eh_positions(parts[3]) if len(parts) >= 4 else ()
                except ValueError:
                    continue
                loaded[word] = StressEntry(word=word, stress_pos=s_idx, yo_pos=y_idx, eh_positions=eh_pos)

        self._user_overrides = loaded
        self._overrides_mtime_ns = stat.st_mtime_ns

    def _persist_overrides_locked(self) -> None:
        """Атомарно сохраняет слой ручных правок пользователя для Windows-версии."""
        self._overrides_path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            "\n".join(entry.to_tsv_line() for entry in self._user_overrides.values()) + "\n"
            if self._user_overrides
            else ""
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".user_stress_overrides_",
            suffix=".tmp",
            dir=str(self._overrides_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmp_fh:
                tmp_fh.write(payload)
            os.replace(tmp_name, self._overrides_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        self._overrides_mtime_ns = self._overrides_path.stat().st_mtime_ns

    def _persist_locked(self) -> None:
        """Атомарно сохраняет словарь в канонический файл и зеркалирует в Android assets."""
        self._primary_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(entry.to_tsv_line() for entry in self._entries.values()) + "\n"

        # Атомарная запись через временный файл в той же директории исключает повреждение TSV.
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ru_stress_dict_",
            suffix=".tmp",
            dir=str(self._primary_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmp_fh:
                tmp_fh.write(payload)
            os.replace(tmp_name, self._primary_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

        self._loaded_mtime_ns = self._primary_path.stat().st_mtime_ns

        # Синхронизируем с Android assets/models/ru_stress_dict.tsv, чтобы обе версии были идентичны.
        if self._android_mirror_path.parent.exists():
            self._android_mirror_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._primary_path, self._android_mirror_path)

    def sync_to_android(self) -> bool:
        """Принудительно синхронизирует канонический словарь в Android assets."""
        with self._lock:
            self._ensure_source_exists()
            if not self._primary_path.is_file():
                return False
            self._android_mirror_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._primary_path, self._android_mirror_path)
            return True

    def get_entry(self, word: str) -> StressEntry | None:
        """Возвращает запись словаря по точному совпадению слова в нижнем регистре."""
        key = word.strip().lower()
        with self._lock:
            self._reload_if_needed()
            return self._entries.get(key)

    def upsert_entry(
        self,
        word: str,
        stress_pos: int,
        yo_pos: int = -1,
        eh_positions: tuple[int, ...] | list[int] = (),
    ) -> tuple[StressEntry, bool]:
        """Добавляет новое слово или обновляет существующую запись с синхронизацией обеих версий.

        Возвращает кортеж (сохранённая запись, created_flag).
        """
        entry = validate_entry(word, stress_pos, yo_pos, eh_positions)
        with self._lock:
            self._reload_if_needed()
            self._reload_overrides_if_needed()
            created = entry.word not in self._entries
            self._entries[entry.word] = entry
            self._user_overrides[entry.word] = entry
            self._persist_locked()
            self._persist_overrides_locked()
            return entry, created

    def delete_entry(self, word: str) -> bool:
        """Удаляет слово из общего словаря и обновляет обе копии."""
        key = word.strip().lower()
        with self._lock:
            self._reload_if_needed()
            self._reload_overrides_if_needed()
            if key not in self._entries:
                return False
            del self._entries[key]
            if key in self._user_overrides:
                del self._user_overrides[key]
                self._persist_overrides_locked()
            self._persist_locked()
            return True

    def search_entries(
        self,
        *,
        query: str = "",
        filter_mode: str = "all",
        exact: bool = False,
        page: int = 1,
        page_size: int = 60,
    ) -> tuple[list[StressEntry], int]:
        """Выполняет быстрый поиск и пагинацию по всем записям общего словаря."""
        q = query.strip().lower()
        safe_page = max(1, int(page))
        safe_size = max(1, min(200, int(page_size)))

        with self._lock:
            self._reload_if_needed()
            items = list(self._entries.values())

        if filter_mode == "yo":
            items = [e for e in items if e.yo_pos >= 0]
        elif filter_mode == "no_yo":
            items = [e for e in items if e.yo_pos < 0]
        elif filter_mode == "eh":
            items = [e for e in items if bool(e.eh_positions)]

        if q:
            if exact:
                items = [e for e in items if e.word == q]
            else:
                # Выводим точное совпадение и префиксные совпадения выше в списке.
                exact_list: list[StressEntry] = []
                prefix_list: list[StressEntry] = []
                substr_list: list[StressEntry] = []
                for e in items:
                    if e.word == q:
                        exact_list.append(e)
                    elif e.word.startswith(q):
                        prefix_list.append(e)
                    elif q in e.word:
                        substr_list.append(e)
                items = exact_list + prefix_list + substr_list

        total = len(items)
        start = (safe_page - 1) * safe_size
        return items[start : start + safe_size], total

    def get_stats(self) -> dict[str, Any]:
        """Возвращает статистику общего словаря и статус синхронизации Windows ↔ Android."""
        with self._lock:
            self._reload_if_needed()
            total = len(self._entries)
            with_yo = sum(1 for e in self._entries.values() if e.yo_pos >= 0)
            with_eh = sum(1 for e in self._entries.values() if bool(e.eh_positions))

        h_win = _file_sha256(self._primary_path)
        h_and = _file_sha256(self._android_mirror_path)
        return {
            "total_words": total,
            "with_yo": with_yo,
            "with_eh": with_eh,
            "without_yo": total - with_yo,
            "primary_path": str(self._primary_path),
            "android_mirror_path": str(self._android_mirror_path),
            "synced": bool(h_win and h_and and h_win == h_and),
        }

    def apply_to_single_word(self, raw_word: str) -> tuple[str, bool]:
        """Применяет общий словарь к одному слову.

        Возвращает (результат, matched_from_dict).
        Если в слове уже есть «+» или буква «ё», словарь исключений не применяется
        (сохраняем точный приоритет RussianStressHelper.java).
        """
        lower = raw_word.lower()
        if "+" in lower or "ё" in lower:
            return raw_word, False

        clean = _CLEAN_WORD_RE.sub("", lower)
        if not clean:
            return raw_word, False

        entry = self.get_entry(clean)
        if entry is None:
            return raw_word, False

        accented = format_word_with_stress(lower, entry.stress_pos, entry.yo_pos, entry.eh_positions)
        return accented, True

    def apply_user_overrides_to_text(self, text: str) -> str:
        """Применяет ручные правки пользователя (user_stress_overrides.tsv) и записи с заменой «е» -> «э».

        Используется на Windows, чтобы неизменённые базовые слова из Android-словаря
        не перекрывали контекстный разрешитель омографов silero-stress (homosolver),
        но любые ручные правки и все слова с твёрдым «э» гарантированно срабатывали.
        """
        if not text:
            return text

        with self._lock:
            self._reload_if_needed()
            self._reload_overrides_if_needed()
            if not self._user_overrides and not self._entries:
                return text

            def _apply_one(raw_word: str) -> str:
                lower = raw_word.lower()
                if "+" in lower or "ё" in lower:
                    return raw_word
                clean = _CLEAN_WORD_RE.sub("", lower)
                entry = self._user_overrides.get(clean)
                if entry is None:
                    base_entry = self._entries.get(clean)
                    if base_entry is not None and base_entry.eh_positions:
                        entry = base_entry
                if entry is None:
                    return raw_word
                return format_word_with_stress(lower, entry.stress_pos, entry.yo_pos, entry.eh_positions)

            def _replace_token(match: re.Match[str]) -> str:
                token = match.group(0)
                if "-" not in token:
                    return _apply_one(token)
                parts = token.split("-")
                out_parts: list[str] = []
                for idx, part in enumerate(parts):
                    if idx == len(parts) - 1 and part.lower() == "то":
                        out_parts.append(part)
                    elif part:
                        out_parts.append(_apply_one(part))
                    else:
                        out_parts.append(part)
                return "-".join(out_parts)

            return _WORD_TOKEN_RE.sub(_replace_token, text)

    def apply_to_text(self, text: str) -> str:
        """Подставляет ударения и «ё» из общего словаря для всех найденных слов в тексте.

        Дефисные слова («что-то», «из-за») разбиваются по частям с сохранением
        неударной частицы «-то», аналогично RussianStressHelper.java.
        """
        if not text:
            return text

        with self._lock:
            self._reload_if_needed()
            if not self._entries:
                return text

            def _replace_token(match: re.Match[str]) -> str:
                token = match.group(0)
                if "-" not in token:
                    res, matched = self.apply_to_single_word(token)
                    return res if matched else token

                parts = token.split("-")
                out_parts: list[str] = []
                for idx, part in enumerate(parts):
                    if idx == len(parts) - 1 and part.lower() == "то":
                        out_parts.append(part)
                    elif part:
                        res, matched = self.apply_to_single_word(part)
                        out_parts.append(res if matched else part)
                    else:
                        out_parts.append(part)
                return "-".join(out_parts)

            return _WORD_TOKEN_RE.sub(_replace_token, text)


# Глобальный экземпляр общего словаря ударений для Windows-бэкенда и редактора.
shared_stress_dict = SharedStressDictionary()
