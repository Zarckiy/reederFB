"""Модуль русской орфоэпической и МФА (IPA) транскрипции для редактора словаря reederFB.

Принимает слово или фразу с разметкой ударений Silero («+» перед ударной гласной)
и возвращает сразу несколько представлений:
- silero: точная строка для синтезатора Silero v5 («не+ё», «ег+о»);
- accented: человекочитаемый текст с диакритическим знаком ударения («неё́», «его́»);
- syllables: разбивка слова на слоги с выделением ударного слога («мо-ло-КО»);
- phonetic_ru: понятная русская орфоэпическая транскрипция («[й’иво́]», «[малако́]»);
- ipa: международная фонетическая транскрипция МФА («/jɪˈvo/», «/məɫɐˈko/»).
"""

from __future__ import annotations

import re
from typing import Any

# Множества букв русского алфавита для орфоэпических правил.
_VOWELS = set("аоуыэиеяёю")
_IOTATED = {"е": "э", "ё": "о", "ю": "у", "я": "а"}
_SOFTENING_VOWELS = set("еёиюя")
_ALWAYS_HARD = set("жшц")
_ALWAYS_SOFT = set("чщй")
_VOICED_TO_VOICELESS = {"б": "п", "в": "ф", "г": "к", "д": "т", "ж": "ш", "з": "с"}
_VOICELESS_TO_VOICED = {"п": "б", "ф": "в", "к": "г", "т": "д", "ш": "ж", "с": "з"}
_VOICELESS_ALL = set("пфктшсхцчщ")
# Шумные звонкие, вызывающие ассимилятивное озвончение предшествующего глухого (без «в» и сонорных).
_OBSTRUENT_VOICED = set("бгджз")
_ACUTE = "\u0301"

# Соответствие базовых русских согласных звуков символам МФА (твёрдый, мягкий).
_CONSONANT_IPA: dict[str, tuple[str, str]] = {
    "б": ("b", "bʲ"),
    "в": ("v", "vʲ"),
    "г": ("ɡ", "ɡʲ"),
    "д": ("d", "dʲ"),
    "ж": ("ʐ", "ʐ"),
    "з": ("z", "zʲ"),
    "й": ("j", "j"),
    "к": ("k", "kʲ"),
    "л": ("ɫ", "lʲ"),
    "м": ("m", "mʲ"),
    "н": ("n", "nʲ"),
    "п": ("p", "pʲ"),
    "р": ("r", "rʲ"),
    "с": ("s", "sʲ"),
    "т": ("t", "tʲ"),
    "ф": ("f", "fʲ"),
    "х": ("x", "xʲ"),
    "ц": ("t͡s", "t͡s"),
    "ч": ("t͡ɕ", "t͡ɕ"),
    "ш": ("ʂ", "ʂ"),
    "щ": ("ɕː", "ɕː"),
}

# Ударные гласные в МФА.
_STRESSED_VOWEL_IPA: dict[str, str] = {
    "а": "a",
    "о": "o",
    "у": "u",
    "э": "e",
    "и": "i",
    "ы": "ɨ",
}

# Слова с окончанием/основой на «-ого/-его», где «г» читается как [в].
_OGO_EXCEPTIONS_KEEP_G = {
    "много",
    "немного",
    "строго",
    "нестрого",
    "убого",
    "полого",
    "дорого",
    "недорого",
    "отрого",
    "логово",
    "итого",
    "ого",
    "этого",  # проверяется отдельно: «этого» читается с [в]!
} - {"этого"}

_WORD_SPLIT_RE = re.compile(r"([А-Яа-яЁё+\-]+)")


def silero_to_accented(text: str) -> str:
    """Преобразует разметку Silero («+» перед гласной) в текст с диакритическим ударением."""
    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        if text[i] == "+" and i + 1 < length and text[i + 1].lower() in _VOWELS:
            out.append(text[i + 1])
            out.append(_ACUTE)
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def split_syllables(word_silero: str) -> str:
    """Разбивает русское слово (в формате Silero) на слоги и выделяет ударный слог прописными."""
    raw = word_silero.strip().lower()
    if not raw:
        return ""

    # Извлекаем чистые буквы и индекс ударной гласной.
    letters: list[str] = []
    stress_idx = -1
    i = 0
    while i < len(raw):
        if raw[i] == "+" and i + 1 < len(raw):
            stress_idx = len(letters)
            letters.append(raw[i + 1])
            i += 2
        elif raw[i].isalpha():
            letters.append(raw[i])
            i += 1
        else:
            i += 1

    clean = "".join(letters)
    vowel_positions = [idx for idx, ch in enumerate(clean) if ch in _VOWELS]
    if stress_idx < 0 and "ё" in clean:
        stress_idx = clean.index("ё")
    # В односложном слове единственная гласная считается ударной, если ударение не указано явно.
    if stress_idx < 0:
        raw_vowels = [idx for idx, ch in enumerate(clean) if ch in _VOWELS]
        if len(raw_vowels) == 1:
            stress_idx = raw_vowels[0]

    if len(vowel_positions) <= 1:
        return clean.upper() if stress_idx >= 0 else clean

    # Делим на слоги по открытому принципу: после гласной захватываем «ь/ъ/й» и один
    # непарный сонорный при стечении, остальные согласные отходят к следующему слогу.
    syllables: list[tuple[int, int]] = []
    start = 0
    for vi in range(len(vowel_positions) - 1):
        cur_v = vowel_positions[vi]
        nxt_v = vowel_positions[vi + 1]
        between = clean[cur_v + 1 : nxt_v]
        cut = cur_v + 1
        if len(between) >= 2 and between[0] in "йьърлмн":
            cut = cur_v + 2
        elif len(between) == 1 and between[0] in "ьъ":
            cut = cur_v + 2
        syllables.append((start, cut))
        start = cut
    syllables.append((start, len(clean)))

    rendered: list[str] = []
    for s_start, s_end in syllables:
        chunk = clean[s_start:s_end]
        if s_start <= stress_idx < s_end:
            rendered.append(chunk.upper())
        else:
            rendered.append(chunk)
    return "-".join(rendered)


def _preprocess_orthoepy(clean: str, stress_idx: int) -> tuple[str, int]:
    """Применяет базовые орфоэпические подстановки с пересчётом индекса ударения."""
    chars = list(clean)

    def _replace_span(start: int, end: int, repl: str) -> None:
        nonlocal stress_idx
        delta = len(repl) - (end - start)
        chars[start:end] = list(repl)
        if stress_idx >= end:
            stress_idx += delta
        elif start <= stress_idx < end:
            stress_idx = start + min(stress_idx - start, max(0, len(repl) - 1))

    word_str = "".join(chars)

    # Особые частотные слова «что», «чтобы», «конечно», «скучно».
    if word_str in ("что", "чтобы", "чтоб"):
        _replace_span(0, 2, "шт")
        word_str = "".join(chars)

    # Окончания прилагательных и местоимений «-ого» / «-его» (его, того, одного, нового -> [в]).
    if word_str in ("его", "него", "кого", "того", "сего", "всего", "чего", "ничего", "одного"):
        g_pos = len(chars) - 2
        if g_pos >= 0 and chars[g_pos] == "г":
            chars[g_pos] = "в"
    elif (
        len(word_str) >= 5
        and (word_str.endswith("ого") or word_str.endswith("его"))
        and word_str not in _OGO_EXCEPTIONS_KEEP_G
    ):
        chars[-2] = "в"

    # Глагольные возвратные окончания «-ться» / «-тся» -> «ца».
    word_str = "".join(chars)
    if word_str.endswith("ться"):
        _replace_span(len(chars) - 4, len(chars), "ца")
    elif word_str.endswith("тся"):
        _replace_span(len(chars) - 3, len(chars), "ца")

    # Упрощение непроизносимых согласных и слитных сочетаний.
    for old, new in (
        ("стн", "сн"),
        ("здн", "зн"),
        ("лнц", "нц"),
        ("рдц", "рц"),
        ("вств", "ств"),
        ("сч", "щ"),
        ("зч", "щ"),
    ):
        while True:
            cur = "".join(chars)
            pos = cur.find(old)
            if pos < 0:
                break
            _replace_span(pos, pos + len(old), new)

    return "".join(chars), stress_idx


def transcribe_word(word_silero: str) -> dict[str, str]:
    """Строит полный набор транскрипций для одного русского слова в формате Silero."""
    raw = word_silero.strip().lower()
    if not raw:
        return {
            "silero": "",
            "accented": "",
            "syllables": "",
            "phonetic_ru": "",
            "ipa": "",
        }

    # Дефисные слова транскрибируем по частям и объединяем через дефис.
    if "-" in raw:
        parts = [transcribe_word(p) for p in raw.split("-") if p]
        if not parts:
            return {"silero": raw, "accented": raw, "syllables": raw, "phonetic_ru": "", "ipa": ""}
        return {
            "silero": "-".join(p["silero"] for p in parts),
            "accented": "-".join(p["accented"] for p in parts),
            "syllables": "-".join(p["syllables"] for p in parts),
            "phonetic_ru": "[" + "-".join(p["phonetic_ru"].strip("[]") for p in parts) + "]",
            "ipa": "/" + "-".join(p["ipa"].strip("/") for p in parts) + "/",
        }

    # Извлекаем буквы слова и позицию ударения.
    letters: list[str] = []
    stress_idx = -1
    i = 0
    while i < len(raw):
        if raw[i] == "+" and i + 1 < len(raw):
            stress_idx = len(letters)
            letters.append(raw[i + 1])
            i += 2
        elif raw[i].isalpha():
            letters.append(raw[i])
            i += 1
        else:
            i += 1

    clean = "".join(letters)
    if not clean:
        return {"silero": raw, "accented": raw, "syllables": raw, "phonetic_ru": "", "ipa": ""}

    if stress_idx < 0 and "ё" in clean:
        stress_idx = clean.index("ё")
    # В односложном слове единственная гласная считается ударной, если ударение не указано явно.
    if stress_idx < 0:
        raw_vowels = [idx for idx, ch in enumerate(clean) if ch in _VOWELS]
        if len(raw_vowels) == 1:
            stress_idx = raw_vowels[0]

    proc, proc_stress = _preprocess_orthoepy(clean, stress_idx)
    vowel_indices = [idx for idx, ch in enumerate(proc) if ch in _VOWELS]

    # Определяем порядковый номер ударного слога для правил предударной/заударной редукции.
    stressed_vowel_ord = -1
    for ord_idx, v_pos in enumerate(vowel_indices):
        if v_pos == proc_stress:
            stressed_vowel_ord = ord_idx
            break

    # Предварительно определяем ассимиляцию согласных по звонкости/глухости справа налево.
    consonants = list(proc)
    n = len(consonants)
    effective_voicing: list[str] = list(consonants)
    for idx in range(n - 1, -1, -1):
        ch = effective_voicing[idx]
        if ch in _VOWELS or ch in "ьъ":
            continue
        # Ищем следующий значимый звук, пропуская «ь»/«ъ».
        nxt_idx = idx + 1
        while nxt_idx < n and effective_voicing[nxt_idx] in "ьъ":
            nxt_idx += 1

        if nxt_idx >= n:
            # Оглушение на абсолютном конце слова.
            if ch in _VOICED_TO_VOICELESS:
                effective_voicing[idx] = _VOICED_TO_VOICELESS[ch]
        else:
            nxt = effective_voicing[nxt_idx]
            if nxt in _VOICELESS_ALL and ch in _VOICED_TO_VOICELESS:
                effective_voicing[idx] = _VOICED_TO_VOICELESS[ch]
            elif nxt in _OBSTRUENT_VOICED and ch in _VOICELESS_TO_VOICED:
                effective_voicing[idx] = _VOICELESS_TO_VOICED[ch]

    ru_tokens: list[str] = []
    ipa_tokens: list[str] = []

    v_ord = 0
    for idx, orig_ch in enumerate(proc):
        if orig_ch in "ьъ":
            continue

        prev_ch = proc[idx - 1] if idx > 0 else ""

        if orig_ch in _VOWELS:
            is_stressed = idx == proc_stress
            is_first_pretonic = stressed_vowel_ord >= 0 and v_ord == stressed_vowel_ord - 1
            after_always_hard = prev_ch in _ALWAYS_HARD
            needs_j = orig_ch in _IOTATED and (idx == 0 or prev_ch in _VOWELS or prev_ch in "ьъ")
            base_v = _IOTATED.get(orig_ch, orig_ch)

            if needs_j:
                ru_tokens.append("й’")
                ipa_tokens.append("j")

            if is_stressed:
                if base_v == "и" and after_always_hard:
                    ru_v = "ы" + _ACUTE
                    ipa_v = "ˈɨ"
                else:
                    ru_v = base_v + _ACUTE
                    ipa_v = "ˈ" + _STRESSED_VOWEL_IPA.get(base_v, base_v)
            else:
                # Безударный вокализм (аканье и иканье). Буква «ё» в сложных словах сохраняет [о].
                if orig_ch == "ё":
                    ru_v = "о"
                    ipa_v = "o"
                elif base_v in ("о", "а"):
                    if orig_ch == "я" and not needs_j:
                        # Безударная «я» после мягкого согласного редуцируется к «и» (иканье).
                        ru_v = "и"
                        ipa_v = "ɪ"
                    elif is_first_pretonic or idx == 0:
                        ru_v = "а"
                        ipa_v = "ɐ"
                    else:
                        ru_v = "а"
                        ipa_v = "ə"
                elif base_v == "э":
                    if after_always_hard:
                        ru_v = "ы"
                        ipa_v = "ɨ"
                    elif orig_ch == "е":
                        ru_v = "и"
                        ipa_v = "ɪ"
                    else:
                        ru_v = "э"
                        ipa_v = "e"
                elif base_v == "и":
                    if after_always_hard:
                        ru_v = "ы"
                        ipa_v = "ɨ"
                    else:
                        ru_v = "и"
                        ipa_v = "ɪ"
                elif base_v == "ы":
                    ru_v = "ы"
                    ipa_v = "ɨ"
                elif base_v == "у":
                    ru_v = "у"
                    ipa_v = "u"
                else:
                    ru_v = base_v
                    ipa_v = base_v

            ru_tokens.append(ru_v)
            ipa_tokens.append(ipa_v)
            v_ord += 1
        else:
            sound = effective_voicing[idx]
            nxt = proc[idx + 1] if idx + 1 < n else ""
            is_soft = False
            if sound in _ALWAYS_SOFT:
                is_soft = True
            elif sound in _ALWAYS_HARD:
                is_soft = False
            elif nxt in _SOFTENING_VOWELS or nxt == "ь":
                is_soft = True

            # Избегаем дублирования одинаковых согласных при стяжении (например, «русский»).
            ru_cons = sound + ("’" if is_soft and sound not in _ALWAYS_HARD else "")
            ipa_pair = _CONSONANT_IPA.get(sound, (sound, sound))
            ipa_cons = ipa_pair[1] if is_soft else ipa_pair[0]

            if ru_tokens and ru_tokens[-1] == ru_cons and sound != "щ":
                # Удлинение сдвоенной согласной.
                if not ru_tokens[-1].endswith("ː"):
                    ru_tokens[-1] = ru_tokens[-1] + "̄"
                if ipa_tokens and not ipa_tokens[-1].endswith("ː"):
                    ipa_tokens[-1] = ipa_tokens[-1] + "ː"
            else:
                ru_tokens.append(ru_cons)
                ipa_tokens.append(ipa_cons)

    return {
        "silero": raw,
        "accented": silero_to_accented(raw),
        "syllables": split_syllables(raw),
        "phonetic_ru": f"[{''.join(ru_tokens)}]",
        "ipa": f"/{''.join(ipa_tokens)}/",
    }


def transcribe_phrase(phrase_silero: str) -> dict[str, Any]:
    """Строит транскрипцию целой фразы, сохраняя пунктуацию и пробелы."""
    if not phrase_silero.strip():
        return {
            "silero": "",
            "accented": "",
            "phonetic_ru": "",
            "ipa": "",
        }

    ru_parts: list[str] = []
    ipa_parts: list[str] = []
    for chunk in _WORD_SPLIT_RE.split(phrase_silero):
        if not chunk:
            continue
        if _WORD_SPLIT_RE.fullmatch(chunk):
            tr = transcribe_word(chunk)
            ru_parts.append(tr["phonetic_ru"].strip("[]"))
            ipa_parts.append(tr["ipa"].strip("/"))
        else:
            ru_parts.append(chunk)
            ipa_parts.append(chunk)

    return {
        "silero": phrase_silero,
        "accented": silero_to_accented(phrase_silero),
        "phonetic_ru": f"[{''.join(ru_parts).strip()}]",
        "ipa": f"/{''.join(ipa_parts).strip()}/",
    }
