"""Парсер электронных книг в форматах FB2, FB2.ZIP и TXT.

Выполняет разбор FictionBook 2.0 XML без внешних зависимостей:
- автоматически определяет кодировку (UTF-8, Windows-1251, KOI8-R);
- извлекает название, автора, аннотацию и встроенную обложку (base64);
- строит оглавление по главам (<section> + <title>);
- разбивает длинные абзацы на комфортные для Silero TTS фрагменты
  (до ~320 символов по границам предложений), чтобы воспроизведение начиналось
  мгновенно, а подсветка текста в читалке шла точно за голосом.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class BookParagraph:
    """Один озвучиваемый фрагмент (абзац, строка стиха или заголовок) внутри главы книги."""

    index: int
    chapter_index: int
    text: str
    is_title: bool = False
    # Семантический тип текстового блока FB2: prose | title | epigraph | poem | cite.
    block_type: str = "prose"
    # Идентификатор смысловой группы (например, «poem_3» объединяет все строки одного стихотворения).
    group_id: str | None = None
    # Признак последней строки строфы (<stanza>) внутри стиха — управляет длиной паузы.
    stanza_end: bool = False


@dataclass
class BookChapter:
    """Метаданные одной главы книги для оглавления и экспорта аудиокниги."""

    index: int
    title: str
    start_paragraph: int
    end_paragraph: int
    paragraph_count: int


@dataclass
class ParsedBook:
    """Полная структурированная модель разобранной книги."""

    id: str
    filename: str
    title: str
    author: str
    annotation: str
    cover_data_url: str | None
    chapters: list[BookChapter]
    paragraphs: list[BookParagraph]

    def to_dict(self) -> dict[str, Any]:
        """Преобразует книгу в JSON-совместимый словарь для сохранения и API."""
        return {
            "id": self.id,
            "filename": self.filename,
            "title": self.title,
            "author": self.author,
            "annotation": self.annotation,
            "cover_data_url": self.cover_data_url,
            "chapters": [asdict(ch) for ch in self.chapters],
            "paragraphs": [asdict(p) for p in self.paragraphs],
        }


def _strip_ns(tag: str) -> str:
    """Убирает XML-пространство имён из имени тега (например, '{...}section' -> 'section')."""
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _extract_text(element: ET.Element) -> str:
    """Извлекает очищенный текст элемента XML вместе со всеми вложенными тегами."""
    parts = [chunk for chunk in element.itertext() if chunk]
    joined = " ".join(parts)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def _split_long_paragraph(text: str, max_chars: int = 340) -> list[str]:
    """Делит слишком длинный абзац на предложения оптимальной длины для Silero TTS.

    Короткие фрагменты синтезируются за 30–60 мс и обеспечивают мгновенный старт
    воспроизведения и плавную подсветку читаемого места на экране.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    # Разбиваем по концам предложений, сохраняя знаки препинания.
    sentences = re.split(r"(?<=[.!?…])\s+", cleaned)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            # Сверхдлинное предложение делим по запятым/точкам с запятой.
            if current:
                chunks.append(current)
                current = ""
            subparts = re.split(r"(?<=[,;—:])\s+", sent)
            sub_buf = ""
            for sub in subparts:
                if not sub_buf:
                    sub_buf = sub
                elif len(sub_buf) + 1 + len(sub) <= max_chars:
                    sub_buf = f"{sub_buf} {sub}"
                else:
                    chunks.append(sub_buf)
                    sub_buf = sub
            if sub_buf:
                chunks.append(sub_buf)
            continue

        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent

    if current:
        chunks.append(current)
    return chunks


def _decode_bytes(raw: bytes) -> str:
    """Надёжно декодирует текстовые или XML-байты с поддержкой UTF-8 и Windows-1251."""
    # Проверяем объявление кодировки в XML-заголовке.
    head = raw[:256].decode("ascii", errors="ignore")
    m = re.search(r'encoding=["\']([^"\']+)["\']', head, re.IGNORECASE)
    candidates = [m.group(1)] if m else []
    candidates.extend(["utf-8-sig", "utf-8", "cp1251", "koi8-r"])

    for enc in candidates:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_cover(root: ET.Element) -> str | None:
    """Извлекает встроенную обложку книги из тега <binary> в формате data URL."""
    cover_href: str | None = None
    binaries: dict[str, tuple[str, str]] = {}

    for elem in root.iter():
        name = _strip_ns(elem.tag)
        if name == "coverpage":
            for img in elem.iter():
                if _strip_ns(img.tag) == "image":
                    for k, v in img.attrib.items():
                        if k.lower().endswith("href"):
                            cover_href = v.lstrip("#")
                            break
        elif name == "binary":
            bid = elem.attrib.get("id", "").strip()
            ctype = elem.attrib.get("content-type", "image/jpeg").strip()
            b64 = re.sub(r"\s+", "", elem.text or "")
            if bid and b64:
                binaries[bid] = (ctype, b64)

    if cover_href and cover_href in binaries:
        ctype, b64 = binaries[cover_href]
        return f"data:{ctype};base64,{b64}"
    return None


def _parse_fb2_xml(raw_xml: bytes, filename: str, book_id: str) -> ParsedBook:
    """Разбирает XML-документ FictionBook 2.0 на метаданные, главы и абзацы."""
    xml_text = _decode_bytes(raw_xml)
    # Убираем некорректные управляющие символы, встречающиеся в старых FB2-файлах.
    xml_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", xml_text)
    # Обновляем encoding в XML-декларации на UTF-8, иначе Expat повторно декодирует
    # уже перекодированные в UTF-8 байты по старой кодировке (например, KOI8-R или windows-1251).
    xml_text = re.sub(
        r'(<\?xml\b[^>]*?encoding=["\'])[^"\']+(["\'])',
        r"\g<1>utf-8\g<2>",
        xml_text,
        count=1,
        flags=re.IGNORECASE,
    )
    root = ET.fromstring(xml_text.encode("utf-8"))

    title = Path(filename).stem
    authors: list[str] = []
    annotation_parts: list[str] = []

    # 1. Читаем метаданные книги из <description>/<title-info>.
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag == "title-info":
            for child in elem:
                ctag = _strip_ns(child.tag)
                if ctag == "book-title":
                    t = _extract_text(child)
                    if t:
                        title = t
                elif ctag == "author":
                    fname = mname = lname = ""
                    for a_child in child:
                        atag = _strip_ns(a_child.tag)
                        if atag == "first-name":
                            fname = _extract_text(a_child)
                        elif atag == "middle-name":
                            mname = _extract_text(a_child)
                        elif atag == "last-name":
                            lname = _extract_text(a_child)
                    full = " ".join(p for p in (fname, mname, lname) if p).strip()
                    if full:
                        authors.append(full)
                elif ctag == "annotation":
                    ann = _extract_text(child)
                    if ann:
                        annotation_parts.append(ann)
            break

    cover_data_url = _extract_cover(root)

    # 2. Обходим основной <body> (пропуская body name="notes" со сносками).
    paragraphs: list[BookParagraph] = []
    chapters: list[BookChapter] = []

    main_body: ET.Element | None = None
    for child in root:
        if _strip_ns(child.tag) == "body":
            if child.attrib.get("name", "").lower() != "notes":
                main_body = child
                break

    # Счётчики смысловых групп внутри книги для стабильных идентификаторов group_id.
    group_counters: dict[str, int] = {"poem": 0, "epigraph": 0, "cite": 0}

    def next_group_id(kind: str) -> str:
        """Генерирует уникальный идентификатор группы (poem_1, epigraph_2, cite_3)."""
        group_counters[kind] = group_counters.get(kind, 0) + 1
        return f"{kind}_{group_counters[kind]}"

    def append_block_text(
        txt: str,
        *,
        ch_idx: int,
        block_type: str,
        group_id: str | None = None,
        is_title: bool = False,
        mark_last_stanza_end: bool = False,
    ) -> None:
        """Разбивает текст на фрагменты оптимальной длины и добавляет их в список абзацев."""
        pieces = _split_long_paragraph(txt)
        for p_i, piece in enumerate(pieces):
            paragraphs.append(
                BookParagraph(
                    index=len(paragraphs),
                    chapter_index=ch_idx,
                    text=piece,
                    is_title=is_title,
                    block_type=block_type,
                    group_id=group_id,
                    stanza_end=(mark_last_stanza_end and p_i == len(pieces) - 1),
                )
            )

    def collect_structured_block(
        block: ET.Element,
        *,
        ch_idx: int,
        kind: str,
        group_id: str,
    ) -> None:
        """Рекурсивно разбирает <poem>, <epigraph> и <cite>, сохраняя строфы (<stanza>) и подписи."""
        for child in block:
            ctag = _strip_ns(child.tag)
            if ctag == "stanza":
                # Собираем все строки <v> внутри строфы; последнюю помечаем stanza_end=True.
                verses = [v for v in child if _strip_ns(v.tag) in {"v", "p"}]
                for v_idx, v_el in enumerate(verses):
                    txt = _extract_text(v_el)
                    if txt:
                        append_block_text(
                            txt,
                            ch_idx=ch_idx,
                            block_type=kind,
                            group_id=group_id,
                            mark_last_stanza_end=(v_idx == len(verses) - 1),
                        )
            elif ctag == "poem":
                # Стихотворение внутри эпиграфа или цитаты сохраняет общую группу родителя.
                collect_structured_block(child, ch_idx=ch_idx, kind=kind, group_id=group_id)
            elif ctag in {"title", "subtitle"}:
                txt = _extract_text(child)
                if txt:
                    append_block_text(
                        txt,
                        ch_idx=ch_idx,
                        block_type="title",
                        group_id=group_id,
                        is_title=True,
                    )
            elif ctag == "text-author":
                txt = _extract_text(child)
                if txt:
                    append_block_text(
                        txt,
                        ch_idx=ch_idx,
                        block_type="cite",
                        group_id=group_id,
                        mark_last_stanza_end=True,
                    )
            elif ctag in {"p", "v"}:
                txt = _extract_text(child)
                if txt:
                    append_block_text(
                        txt,
                        ch_idx=ch_idx,
                        block_type=kind,
                        group_id=group_id,
                    )
            elif ctag in {"epigraph", "cite"}:
                collect_structured_block(child, ch_idx=ch_idx, kind=ctag, group_id=group_id)

    def collect_section(sec: ET.Element, depth: int = 0) -> None:
        """Рекурсивно собирает секции FB2 в плоский список глав и абзацев."""
        sub_sections = [c for c in sec if _strip_ns(c.tag) == "section"]
        direct_blocks = [
            c for c in sec if _strip_ns(c.tag) in {"p", "subtitle", "cite", "poem", "epigraph"}
        ]
        sec_title = ""
        for c in sec:
            if _strip_ns(c.tag) == "title":
                sec_title = _extract_text(c)
                break

        if direct_blocks or not sub_sections:
            ch_idx = len(chapters)
            ch_title = sec_title or f"Глава {ch_idx + 1}"
            start_p = len(paragraphs)

            if sec_title:
                paragraphs.append(
                    BookParagraph(
                        index=len(paragraphs),
                        chapter_index=ch_idx,
                        text=sec_title,
                        is_title=True,
                        block_type="title",
                    )
                )

            for block in direct_blocks:
                btag = _strip_ns(block.tag)
                if btag in {"poem", "cite", "epigraph"}:
                    gid = next_group_id(btag)
                    before_len = len(paragraphs)
                    collect_structured_block(block, ch_idx=ch_idx, kind=btag, group_id=gid)
                    # Резервный путь для нестандартных FB2, где текст лежит глубже без <stanza>.
                    if len(paragraphs) == before_len:
                        for sub_p in block.iter():
                            if _strip_ns(sub_p.tag) in {"p", "v"}:
                                txt = _extract_text(sub_p)
                                if txt:
                                    append_block_text(
                                        txt,
                                        ch_idx=ch_idx,
                                        block_type=btag,
                                        group_id=gid,
                                    )
                else:
                    txt = _extract_text(block)
                    is_sub = btag == "subtitle"
                    append_block_text(
                        txt,
                        ch_idx=ch_idx,
                        block_type="title" if is_sub else "prose",
                        is_title=is_sub,
                    )

            end_p = len(paragraphs) - 1
            if end_p >= start_p:
                chapters.append(
                    BookChapter(
                        index=ch_idx,
                        title=ch_title,
                        start_paragraph=start_p,
                        end_paragraph=end_p,
                        paragraph_count=end_p - start_p + 1,
                    )
                )

        for sub in sub_sections:
            collect_section(sub, depth + 1)

    if main_body is not None:
        top_sections = [c for c in main_body if _strip_ns(c.tag) == "section"]
        if top_sections:
            for s in top_sections:
                collect_section(s)
        else:
            collect_section(main_body)

    if not paragraphs:
        raise ValueError("В FB2-файле не найден читаемый текст.")

    return ParsedBook(
        id=book_id,
        filename=filename,
        title=title,
        author=", ".join(authors) if authors else "Неизвестный автор",
        annotation=" ".join(annotation_parts)[:800],
        cover_data_url=cover_data_url,
        chapters=chapters,
        paragraphs=paragraphs,
    )


def _parse_txt(raw_bytes: bytes, filename: str, book_id: str) -> ParsedBook:
    """Разбирает обычный текстовый файл TXT на главы и озвучиваемые фрагменты."""
    text = _decode_bytes(raw_bytes)
    lines = text.splitlines()
    paragraphs: list[BookParagraph] = []
    chapters: list[BookChapter] = []

    current_title = "Текст книги"
    start_p = 0
    chapter_re = re.compile(r"^(глава|часть|пролог|эпилог)\b.*$", re.IGNORECASE)

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if chapter_re.match(line) and len(line) <= 100 and len(paragraphs) > start_p:
            chapters.append(
                BookChapter(
                    index=len(chapters),
                    title=current_title,
                    start_paragraph=start_p,
                    end_paragraph=len(paragraphs) - 1,
                    paragraph_count=len(paragraphs) - start_p,
                )
            )
            current_title = line
            start_p = len(paragraphs)
            paragraphs.append(
                BookParagraph(
                    index=len(paragraphs),
                    chapter_index=len(chapters),
                    text=line,
                    is_title=True,
                    block_type="title",
                )
            )
            continue

        ch_idx = len(chapters)
        for piece in _split_long_paragraph(line):
            paragraphs.append(
                BookParagraph(
                    index=len(paragraphs),
                    chapter_index=ch_idx,
                    text=piece,
                    is_title=False,
                )
            )

    if len(paragraphs) > start_p:
        chapters.append(
            BookChapter(
                index=len(chapters),
                title=current_title,
                start_paragraph=start_p,
                end_paragraph=len(paragraphs) - 1,
                paragraph_count=len(paragraphs) - start_p,
            )
        )

    if not paragraphs:
        raise ValueError("Текстовый файл пуст.")

    return ParsedBook(
        id=book_id,
        filename=filename,
        title=Path(filename).stem,
        author="Текстовый файл",
        annotation="",
        cover_data_url=None,
        chapters=chapters,
        paragraphs=paragraphs,
    )


def parse_book_bytes(raw_bytes: bytes, filename: str) -> ParsedBook:
    """Определяет формат (.fb2, .fb2.zip, .zip, .txt) и возвращает разобранную книгу."""
    book_id = hashlib.sha1(raw_bytes[:65536] + filename.encode("utf-8")).hexdigest()[:12]
    lower = filename.lower()
    parser_log = logging.getLogger("reederfb.parser")

    try:
        if lower.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                fb2_names = [n for n in zf.namelist() if n.lower().endswith(".fb2")]
                if not fb2_names:
                    raise ValueError("Внутри ZIP-архива не найден файл .fb2.")
                inner_bytes = zf.read(fb2_names[0])
                parsed = _parse_fb2_xml(inner_bytes, fb2_names[0], book_id)
                fmt = "fb2.zip"
        elif lower.endswith(".fb2"):
            parsed = _parse_fb2_xml(raw_bytes, filename, book_id)
            fmt = "fb2"
        elif lower.endswith(".txt"):
            parsed = _parse_txt(raw_bytes, filename, book_id)
            fmt = "txt"
        else:
            raise ValueError("Поддерживаются форматы .fb2, .fb2.zip и .txt.")
    except Exception:
        parser_log.exception("Ошибка разбора файла книги '%s' (%d байт)", filename, len(raw_bytes))
        raise

    parser_log.info(
        "Разобрана книга '%s' (id=%s, формат=%s): глав=%d, абзацев=%d",
        filename,
        parsed.id,
        fmt,
        len(parsed.chapters),
        len(parsed.paragraphs),
    )
    return parsed
