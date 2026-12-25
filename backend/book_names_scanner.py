"""Автосканер имён и фамилий персонажей из книг (.fb2, .fb2.zip, .txt и библиотеки reederFB).

Анализирует весь текст книги, находит слова с заглавной буквы не в начале предложений
(а также после инициалов, званий и личных имён), отфильтровывает обычные слова,
группирует падежные формы одного персонажа в единую карточку и показывает,
как книга будет озвучена прямо сейчас.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from .phonetics import transcribe_word
from .surnames import (
    _is_capitalized_name,
    _is_name_or_title_marker,
    guess_declension,
    shared_surnames,
)
from .text_processor import apply_russian_stress

_WORD_SPAN_RE = re.compile(r"[А-Яа-яЁё]+")
_SENTENCE_END_RE = re.compile(r"[.!?…\n\r]")

# Служебные слова, обращения, географические/временные слова, которые не стоит считать фамилиями.
_STOP_WORDS: set[str] = {
    "глава", "часть", "том", "книга", "пролог", "эпилог", "примечание", "автор",
    "россия", "москва", "петербург", "ленинград", "европа", "америка", "англия", "франция",
    "германия", "италия", "испания", "китай", "япония", "лондон", "париж", "берлин", "рим",
    "январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь",
    "октябрь", "ноябрь", "декабрь", "понедельник", "вторник", "среда", "четверг", "пятница",
    "суббота", "воскресенье", "бог", "бога", "богу", "богом", "господь", "господа", "господи",
    "земля", "земли", "земле", "землю", "солнце", "луна", "север", "юг", "восток", "запад",
    "нет", "да", "вот", "там", "тут", "здесь", "теперь", "потом", "тогда", "когда", "если",
    "что", "кто", "как", "где", "куда", "откуда", "почему", "зачем", "чтобы", "хотя", "ведь",
    "однако", "впрочем", "конечно", "может", "быть", "надо", "нужно", "можно", "нельзя",
    "он", "она", "оно", "они", "мы", "вы", "ты", "его", "её", "ее", "их", "наш", "ваш", "свой",
    "этот", "эта", "это", "эти", "тот", "та", "то", "те", "весь", "вся", "всё", "все", "сам",
    "господин", "госпожа", "мистер", "миссис", "мисс", "доктор", "профессор", "капитан",
    "майор", "полковник", "генерал", "лейтенант", "сержант", "инспектор", "комиссар",
    "товарищ", "гражданин", "князь", "княгиня", "граф", "графиня", "барон", "лорд", "леди",
    "сэр", "отец", "мать", "брат", "сестра", "дядя", "тётя", "тетя", "дед",
}

# Суффиксы падежных форм фамилий для автоматической лемматизации.
_OV_SUFS = ("овым", "овых", "овой", "овы", "ова", "ову", "ове")
_EV_SUFS = ("евым", "евых", "евой", "евы", "ева", "еву", "еве")
_YOV_SUFS = ("ёвым", "ёвых", "ёвой", "ёвы", "ёва", "ёву", "ёве")
_IN_SUFS = ("иным", "иных", "иной", "ины", "ина", "ину", "ине")
_YN_SUFS = ("ыным", "ыных", "ыной", "ыны", "ына", "ыну", "ыне")
_SKIY_SUFS = ("ского", "скому", "ским", "ском", "ская", "ской", "скую", "ские", "ских", "скими")
_TSKIY_SUFS = ("цкого", "цкому", "цким", "цком", "цкая", "цкой", "цкую", "цкие", "цких", "цкими")


def _extract_stress_and_yo(silero_word: str) -> tuple[int, int]:
    """Извлекает индексы stress_pos и yo_pos (относительно слова без «+») из разметки Silero."""
    clean_chars: list[str] = []
    stress_pos = -1
    yo_pos = -1
    i = 0
    w = silero_word.strip().lower()
    while i < len(w):
        if w[i] == "+" and i + 1 < len(w):
            stress_pos = len(clean_chars)
            i += 1
        elif w[i].isalpha():
            if w[i] == "ё" and yo_pos < 0:
                yo_pos = len(clean_chars)
            clean_chars.append(w[i])
            i += 1
        else:
            i += 1
    return stress_pos, yo_pos


def _normalize_candidate_lemma(word: str, known_words: set[str]) -> str:
    """Сводит падежную форму имени/фамилии к базовой лемме для группировки карточек."""
    hit = shared_surnames.lookup_form(word)
    if hit is not None:
        return hit[2]

    if len(word) >= 6:
        for suf in _SKIY_SUFS:
            if word.endswith(suf):
                return word[: -len(suf)] + "ский"
        for suf in _TSKIY_SUFS:
            if word.endswith(suf):
                return word[: -len(suf)] + "цкий"

    if len(word) >= 5:
        for suf in _OV_SUFS:
            if word.endswith(suf):
                cand = word[: -len(suf)] + "ов"
                if len(cand) >= 4:
                    return cand
        for suf in _EV_SUFS:
            if word.endswith(suf):
                cand = word[: -len(suf)] + "ев"
                if len(cand) >= 4:
                    return cand
        for suf in _YOV_SUFS:
            if word.endswith(suf):
                cand = word[: -len(suf)] + "ёв"
                if len(cand) >= 4:
                    return cand
        for suf in _IN_SUFS:
            if word.endswith(suf):
                cand = word[: -len(suf)] + "ин"
                if len(cand) >= 4 and (cand in known_words or len(word) >= 6):
                    return cand
        for suf in _YN_SUFS:
            if word.endswith(suf):
                cand = word[: -len(suf)] + "ын"
                if len(cand) >= 4 and (cand in known_words or len(word) >= 6):
                    return cand

    # Для мужских основ на согласную (Поттера -> Поттер, Холмсу -> Холмс).
    for suf in ("ами", "ом", "ем", "ов", "ам", "ах", "а", "у", "е", "ы"):
        if len(word) - len(suf) >= 4 and word.endswith(suf):
            cand = word[: -len(suf)]
            if cand in known_words:
                return cand

    # Для женских основ на -а/-я (Гермионы -> Гермиона).
    for suf in ("ой", "ей", "ы", "и", "е", "у", "ю"):
        if len(word) - len(suf) >= 3 and word.endswith(suf):
            stem = word[: -len(suf)]
            if (stem + "а") in known_words:
                return stem + "а"
            if (stem + "я") in known_words:
                return stem + "я"

    return word


def scan_book_paragraphs(
    paragraphs: list[str],
    *,
    min_count: int = 2,
    max_results: int = 120,
) -> dict[str, Any]:
    """Сканирует абзацы книги и возвращает сгруппированный список имён и фамилий персонажей."""
    total_counts: Counter[str] = Counter()
    cap_mid_counts: Counter[str] = Counter()
    cap_start_counts: Counter[str] = Counter()
    sample_contexts: dict[str, str] = {}

    for raw_para in paragraphs:
        if not raw_para:
            continue
        matches = list(_WORD_SPAN_RE.finditer(raw_para))
        if not matches:
            continue

        for idx, m in enumerate(matches):
            tok = m.group(0)
            low = tok.lower()
            if len(low) < 3:
                continue

            total_counts[low] += 1
            if not _is_capitalized_name(tok):
                continue

            start, end = m.span()
            gap_before = raw_para[matches[idx - 1].end() : start] if idx > 0 else raw_para[:start]
            is_sent_start = (idx == 0) or bool(_SENTENCE_END_RE.search(gap_before))
            prev_low = matches[idx - 1].group(0).lower() if idx > 0 else ""
            prev_is_marker = idx > 0 and _is_name_or_title_marker(prev_low)

            if not is_sent_start or prev_is_marker:
                cap_mid_counts[low] += 1
                if low not in sample_contexts:
                    ctx_start = max(0, start - 45)
                    ctx_end = min(len(raw_para), end + 55)
                    snippet = raw_para[ctx_start:ctx_end].strip()
                    if ctx_start > 0:
                        snippet = "…" + snippet
                    if ctx_end < len(raw_para):
                        snippet = snippet + "…"
                    sample_contexts[low] = snippet
            else:
                cap_start_counts[low] += 1

    # Отбираем слова, которые стабильно пишутся с заглавной буквы внутри предложений.
    # Фильтр min_count применяем ПОСЛЕ группировки падежных форм, чтобы
    # «Фандорин (1) + Фандорина (1) + Фандориным (1)» и «Корвус (1) + Корвуса (1)» не терялись.
    proper_forms: set[str] = set()
    for word, mid_cnt in cap_mid_counts.items():
        if word in _STOP_WORDS:
            continue
        cap_total = mid_cnt + cap_start_counts[word]
        all_total = total_counts[word]
        if (cap_total / max(1, all_total)) >= 0.60 or mid_cnt >= 3:
            proper_forms.add(word)

    # Группируем падежные формы одного персонажа под общую лемму.
    groups: dict[str, list[str]] = defaultdict(list)
    for form in proper_forms:
        lemma = _normalize_candidate_lemma(form, proper_forms)
        if lemma in _STOP_WORDS:
            continue
        groups[lemma].append(form)

    # Формируем итоговые карточки, сортируя по убыванию частоты упоминаний в книге.
    ranked: list[tuple[int, str, list[str]]] = []
    for lemma, forms in groups.items():
        total_mentions = sum(cap_mid_counts[f] + cap_start_counts[f] for f in forms)
        if total_mentions >= min_count:
            forms_sorted = sorted(
                forms,
                key=lambda f: cap_mid_counts[f] + cap_start_counts[f],
                reverse=True,
            )
            ranked.append((total_mentions, lemma, forms_sorted))

    ranked.sort(key=lambda x: (-x[0], x[1]))
    ranked = ranked[:max_results]

    results: list[dict[str, Any]] = []
    in_dict_count = 0

    for mentions, lemma, forms_sorted in ranked:
        existing = shared_surnames.get_by_lemma(lemma)
        if existing is not None:
            in_dict_count += 1
            decl = existing.declension
            case_mode = existing.case_mode
            current_silero = shared_surnames.lookup_form(lemma)[0]  # type: ignore[index]
            s_pos = existing.stress_pos
            y_pos = existing.yo_pos
        else:
            decl = guess_declension(lemma)
            # Если слово встречалось в книге и со строчной буквы — безопаснее предложить режим cap.
            lower_occ = sum(
                total_counts[f] - (cap_mid_counts[f] + cap_start_counts[f])
                for f in forms_sorted
            )
            case_mode = "cap" if lower_occ > 0 else "any"
            current_silero = apply_russian_stress(lemma, use_shared_dict=False).strip()
            s_pos, y_pos = _extract_stress_and_yo(current_silero)

        tr = transcribe_word(current_silero)
        sample = next((sample_contexts[f] for f in forms_sorted if f in sample_contexts), "")

        results.append(
            {
                "lemma": lemma,
                "count": mentions,
                "declension": decl,
                "case_mode": case_mode,
                "in_surnames_dict": existing is not None,
                "forms_in_book": forms_sorted[:8],
                "sample_context": sample,
                "current_silero": tr["silero"],
                "current_accented": tr["accented"],
                "current_phonetic_ru": tr["phonetic_ru"],
                "current_ipa": tr["ipa"],
                "suggested_stress_pos": s_pos,
                "suggested_yo_pos": y_pos,
            }
        )

    return {
        "total_paragraphs": len(paragraphs),
        "found_total": len(results),
        "in_dict_count": in_dict_count,
        "new_count": len(results) - in_dict_count,
        "items": results,
    }
