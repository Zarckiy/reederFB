"""Лицензионно чистый русский IPA G2P-конвертер для VITS/Piper ONNX-моделей (без espeak-ng / GPLv3).

Преобразует уже акцентуированный русский текст (с '+' перед ударной гласной, 'ё' и 'э',
подготовленный нашим text_processor.py / silero-stress / словарём фамилий и омографов)
в последовательность IPA-символов и целочисленных phoneme_ids по таблице phoneme_id_map
из .onnx.json модели.

Алгоритм побитово синхронизирован с Android-портом RussianIpaG2p.java.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

_VOWELS = set("аеёиоуыэюя")
_SOFTENING_VOWELS = set("еёиюя")
_IOTATED_VOWELS = set("еёюя")
_ALWAYS_HARD = set("жшц")
_PAIRED_CONSONANTS = set("пбтдкгфвсзмнлрх")

_VOICED_TO_VOICELESS = {
    "б": "п",
    "в": "ф",
    "г": "к",
    "д": "т",
    "ж": "ш",
    "з": "с",
}
_VOICELESS_TO_VOICED = {
    "п": "б",
    "ф": "в",
    "к": "г",
    "т": "д",
    "ш": "ж",
    "с": "з",
}
_VOICELESS_SET = set("пфктшсхцчщ")
_TRUE_VOICED_OBSTRUENTS = set("бгджз")  # «в» не озвончает предшествующий глухой в русском языке

_CONS_HARD_IPA = {
    "п": "p",
    "б": "b",
    "т": "t",
    "д": "d",
    "к": "k",
    "г": "ɡ",
    "ф": "f",
    "в": "v",
    "с": "s",
    "з": "z",
    "м": "m",
    "н": "n",
    "л": "ɭ",
    "р": "r",
    "х": "x",
    "ж": "ʒ",
    "ш": "ʃ",
    "ц": "ts",
    "ч": "tɕ",
    "щ": "ɕ",
    "й": "j",
}
_CONS_SOFT_IPA = {
    "п": "pʲ",
    "б": "bʲ",
    "т": "tʲ",
    "д": "dʲ",
    "к": "kʲ",
    "г": "ɡʲ",
    "ф": "fʲ",
    "в": "vʲ",
    "с": "sʲ",
    "з": "zʲ",
    "м": "mʲ",
    "н": "nʲ",
    "л": "ɭʲ",
    "р": "rʲ",
    "х": "xʲ",
}

# Слова-исключения, где «чн» произносится как «шн», а «что» — как «што».
_CHTO_WORDS = {"что", "чтобы", "чтоб", "чтото", "ничто", "нечто", "коечто"}
_SHN_WORDS = {"конечно", "скучно", "нарочно", "яичница", "скворечник", "пустячный", "горчичник", "прачечная"}
_OGO_EXCEPTIONS = {"много", "немного", "строго", "дорого", "недорого", "убого", "полого", "лого"}

# Безударные служебные слова (предлоги, союзы, частицы): в связной речи они не несут ударения ˈ,
# благодаря чему фразы («за эту рвань», «не дам», «по дороге», «в том же доме») звучат естественно.
# Союз «но» намеренно исключён, чтобы «о» не редуцировалось в «а/ы» («но сдержался» != «не сдержался»).
_UNSTRESSED_CLITICS = frozenset(
    {
        "в", "во", "с", "со", "к", "ко", "у", "о", "об", "обо", "от", "ото", "из", "изо",
        "на", "за", "по", "под", "подо", "над", "надо", "при", "про", "без", "безо",
        "для", "до", "и", "а", "да", "же", "ж", "бы", "б", "ли", "ль", "не", "ни",
    }
)
# Предлоги и союзы, перед которыми естественно ставить лёгкую синтагматическую микропаузу.
_SYNTAGM_STARTERS = frozenset(
    {
        "за", "на", "под", "над", "перед", "через", "между", "после", "вокруг", "возле", "около",
        "против", "среди", "вместо", "ради", "кроме", "сквозь", "без", "для", "при", "про",
        "от", "из", "до", "по", "в", "во", "с", "со", "к", "ко", "у", "о", "об",
        "и", "а", "но", "что", "чтобы", "где", "когда", "как", "если", "пока", "хотя",
    }
)
# Слова-модификаторы (местоимения/определители), которые нельзя отделять паузой от следующего слова.
_SYNTAGM_NON_END = _UNSTRESSED_CLITICS | frozenset(
    {
        "эту", "этот", "эта", "эти", "этого", "этой", "этим", "этих", "это",
        "мой", "моя", "моё", "мои", "моего", "моей", "твой", "твоя", "свой", "своя",
        "наш", "наша", "ваш", "ваша", "его", "её", "их",
        "тот", "та", "то", "те", "того", "той", "тем", "тех",
        "весь", "вся", "всё", "все", "всего", "всей", "всех", "каждый", "любой", "самый",
    }
)
# Падежные окончания прилагательных/причастий (длиной >= 5 букв), чтобы не разрывать «медного | гроша».
_ADJ_ENDINGS = (
    "ого", "его", "ому", "ему", "ыми", "ими", "ых", "их", "ым", "им",
    "ой", "ей", "ую", "юю", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие",
)
_ENCLITIC_PARTICLES = frozenset({"же", "ж", "бы", "б", "ли", "ль"})

_TOKEN_RE = re.compile(r"([А-Яа-яЁё+]+|[A-Za-z]+|[,.;:!?—–\-…]+|\s+)")


def _strip_stress_lower(tok: str) -> str:
    """Возвращает слово в нижнем регистре без маркера ударения '+'."""
    return tok.replace("+", "").lower()


def _looks_like_modifier(word_low: str) -> bool:
    """Проверяет, что слово — предлог/местоимение/прилагательное, которое не стоит отрывать от следующего."""
    if word_low in _SYNTAGM_NON_END:
        return True
    if len(word_low) >= 5 and word_low.endswith(_ADJ_ENDINGS):
        return True
    return False


def _apply_orthoepy_word(raw_word: str) -> tuple[str, int]:
    """Извлекает позицию ударной гласной (индекс по буквам) и применяет базовую русскую орфоэпию."""
    letters: list[str] = []
    stress_idx = -1
    pending_stress = False

    for ch in raw_word.lower():
        if ch == "+":
            pending_stress = True
            continue
        if ch in _VOWELS and pending_stress:
            stress_idx = len(letters)
            pending_stress = False
        elif ch == "ё" and stress_idx < 0:
            stress_idx = len(letters)
        letters.append(ch)

    word = "".join(letters)
    if not word:
        return "", -1

    # Если слово односложное с одной гласной — она ударная.
    vowel_positions = [i for i, c in enumerate(word) if c in _VOWELS]
    if stress_idx < 0 and len(vowel_positions) == 1:
        stress_idx = vowel_positions[0]

    # Фиксируем ударную позицию через временный маркер, чтобы орфоэпические замены не сбили индекс.
    def mark(w: str, s_idx: int) -> str:
        if 0 <= s_idx < len(w):
            return w[:s_idx] + "+" + w[s_idx:]
        return w

    marked = mark(word, stress_idx)

    # 1. «что / чтобы» -> «што / штобы».
    if word in _CHTO_WORDS:
        marked = marked.replace("чт", "шт", 1)
    # 2. «конечно / скучно» -> «шн».
    if word in _SHN_WORDS:
        marked = marked.replace("чн", "шн")
    # 3. Возвратные глаголы «-тся / -ться» -> «ца».
    if word.endswith("ться"):
        marked = re.sub(r"тьс(\+?)я$", r"ц\1а", marked)
    elif word.endswith("тся"):
        marked = re.sub(r"тс(\+?)я$", r"ц\1а", marked)
    # 4. Окончание родительного падежа «-ого / -его» -> «-ово / -ево» (кроме «много», «дорого» и т.п.).
    if (
        len(word) >= 3
        and word not in _OGO_EXCEPTIONS
        and (word.endswith("ого") or word.endswith("его") or word == "сегодня")
    ):
        if word == "сегодня":
            marked = marked.replace("г", "в", 1)
        else:
            marked = re.sub(r"([ое])г(\+?)о$", r"\1в\2о", marked)
    # 5. Непроизносимые согласные в частых кластерах.
    marked = marked.replace("стн", "сн").replace("здн", "зн")
    marked = marked.replace("лнц", "нц").replace("рдц", "рц")
    marked = marked.replace("вств", "ств")
    # 6. «сч / зч» -> «щ».
    marked = marked.replace("сч", "щ").replace("зч", "щ")

    # Распаковываем обратно чистые буквы + точный индекс ударной гласной.
    out_letters: list[str] = []
    out_stress = -1
    pend = False
    for ch in marked:
        if ch == "+":
            pend = True
            continue
        if pend and ch in _VOWELS:
            out_stress = len(out_letters)
            pend = False
        out_letters.append(ch)
    return "".join(out_letters), out_stress


def _word_to_ipa(
    raw_word: str,
    *,
    is_clitic: bool = False,
    next_word_first_char: str = "",
    legacy_piper_hacks: bool = True,
) -> str:
    """Конвертирует одно русское акцентуированное слово в IPA-строку формата Piper.

    Параметр legacy_piper_hacks включает костыли для готовых моделей Piper (dmitri/denis),
    такие как удвоение начального твёрдого 'р' в 'rr'; для собственных моделей отключается.
    """
    word, stress_idx = _apply_orthoepy_word(raw_word)
    if not word:
        return ""
    if is_clitic:
        stress_idx = -1

    chars = list(word)
    n = len(chars)

    # Вычисляем номер слога для каждого индекса, чтобы различать 1-й предударный (a) и дальние (ʌ).
    vowel_indices = [i for i, c in enumerate(chars) if c in _VOWELS]
    stress_syll_pos = -1
    if stress_idx in vowel_indices:
        stress_syll_pos = vowel_indices.index(stress_idx)

    # Ассимиляция по звонкости/глухости и оглушение на конце слова.
    effective = list(chars)
    # Однобуквенный предлог «в» оглушается в «ф» только перед глухим согласным следующего слова
    # («в том» -> f tˈom), а перед гласными/сонорными/звонкими остаётся звонким («в реке» -> v rʲɪkʲˈe).
    if word == "в":
        if next_word_first_char in _VOICELESS_SET:
            effective[0] = "ф"
    else:
        # Оглушение на конце слова (и перед конечным «ь»).
        last_cons_idx = n - 1
        if last_cons_idx > 0 and effective[last_cons_idx] == "ь":
            last_cons_idx -= 1
        if last_cons_idx >= 0 and effective[last_cons_idx] in _VOICED_TO_VOICELESS:
            effective[last_cons_idx] = _VOICED_TO_VOICELESS[effective[last_cons_idx]]

    # Регрессивная ассимиляция (справа налево).
    for i in range(n - 2, -1, -1):
        cur = effective[i]
        nxt = effective[i + 1]
        if nxt == "ь" and i + 2 < n:
            nxt = effective[i + 2]
        if cur in _VOICED_TO_VOICELESS and nxt in _VOICELESS_SET:
            effective[i] = _VOICED_TO_VOICELESS[cur]
        elif cur in _VOICELESS_TO_VOICED and nxt in _TRUE_VOICED_OBSTRUENTS:
            effective[i] = _VOICELESS_TO_VOICED[cur]

    ipa_parts: list[str] = []
    syll_cursor = 0

    for i, ch in enumerate(effective):
        if ch in ("ь", "ъ"):
            continue

        if ch in _VOWELS:
            is_stressed = i == stress_idx
            is_pre_stressed = (stress_syll_pos > 0 and syll_cursor == stress_syll_pos - 1) or i == 0
            syll_cursor += 1
            cur_syll = syll_cursor - 1
            is_post_stressed = stress_syll_pos >= 0 and cur_syll > stress_syll_pos
            is_word_end = i == n - 1
            # Окончания на '-ям/-ях/-ят' и т.п. в заударной позиции звучат ближе к редуцированному 'ʌ', чем к 'ɪ'.
            is_post_stressed_ending = is_post_stressed and (
                is_word_end or (i == n - 2 and chars[n - 1] in ("м", "х", "т"))
            )

            prev_orig = chars[i - 1] if i > 0 else ""
            after_sep_or_vowel = i == 0 or prev_orig in _VOWELS or prev_orig in ("ъ", "ь")
            after_hard_only = prev_orig in _ALWAYS_HARD

            if ch in _IOTATED_VOWELS and after_sep_or_vowel:
                ipa_parts.append("j")
            elif ch == "и" and prev_orig == "ь":
                ipa_parts.append("j")

            if is_stressed:
                ipa_parts.append("ˈ")
                if ch == "а":
                    ipa_parts.append("a" if (after_sep_or_vowel or prev_orig in ("ч", "щ", "й")) else "ɑ")
                elif ch == "я":
                    ipa_parts.append("a")
                elif ch == "о":
                    ipa_parts.append("o")
                elif ch == "ё":
                    ipa_parts.append("ɵ")
                elif ch == "у":
                    ipa_parts.append("u")
                elif ch == "ю":
                    ipa_parts.append("u" if after_sep_or_vowel else 'u"')
                elif ch == "ы":
                    ipa_parts.append("y")
                elif ch == "и":
                    ipa_parts.append("y" if after_hard_only else "i")
                elif ch == "е":
                    # В русском языке ударное «е» перед твёрдой согласной («ослеп», «хлеб», «лес», «свет»,
                    # «нет», «белый», «человек») открытое [ɛ], а перед мягкой («день», «дети», «петь»)
                    # или на конце слова («тебе», «мне») — закрытое [e].
                    nxt_c = chars[i + 1] if i + 1 < n else ""
                    nxt2_c = chars[i + 2] if i + 2 < n else ""
                    next_is_hard_cons = (
                        bool(nxt_c)
                        and nxt_c not in _VOWELS
                        and nxt_c not in ("ь", "ъ", "ч", "щ", "й")
                        and nxt2_c not in _SOFTENING_VOWELS
                        and nxt2_c != "ь"
                    )
                    ipa_parts.append("ɛ" if (after_hard_only or next_is_hard_cons) else "e")
                elif ch == "э":
                    ipa_parts.append("ɛ")
            else:
                if ch in ("а", "о"):
                    ipa_parts.append("a" if is_pre_stressed else "ʌ")
                elif ch == "я":
                    # Конечная и заударная гласная 'я' («разбрызгивая», «добрая», «синяя», «песня», «землям»)
                    # произносится как 'ʌ' (после йота/мягкой согласной), а не 'ɪ', чтобы не звучало как 'и/й'.
                    if is_word_end or is_post_stressed_ending or (is_post_stressed and after_sep_or_vowel):
                        ipa_parts.append("ʌ")
                    else:
                        ipa_parts.append("y" if after_hard_only else "ɪ")
                elif ch == "е":
                    # Конечное заударное 'е' после всегда твёрдых шипящих/ц («солнце», «сердце», «тоже», «выше»)
                    # редуцируется в 'ʌ', тогда как в середине слова («жена», «цена») сохраняется 'y'.
                    if after_hard_only:
                        ipa_parts.append("ʌ" if is_word_end else "y")
                    else:
                        ipa_parts.append("ɪ")
                elif ch == "и":
                    # В обучающем датасете Piper (phoneme_counts) все русские «и» (и ударные, и безударные)
                    # представлены токеном 'i' (5628 раз), тогда как 'ɪ' (2652) используется для безударных «е/я».
                    # Использование 'i' для безударной «и» возвращает чёткость («хозяину», «гнилая», «в моли»).
                    ipa_parts.append("y" if after_hard_only else "i")
                elif ch == "ё":
                    ipa_parts.append("ɵ")
                elif ch == "э":
                    ipa_parts.append("ɛ")
                elif ch == "у":
                    ipa_parts.append("u")
                elif ch == "ю":
                    ipa_parts.append("u" if after_sep_or_vowel else 'u"')
                elif ch == "ы":
                    ipa_parts.append("y")
            continue

        # Согласная буква.
        nxt = chars[i + 1] if i + 1 < n else ""
        # Удвоенные одинаковые согласные («нн», «сс», «лл») схлопываем, чтобы модель не заикалась.
        if i > 0 and effective[i] == effective[i - 1] and chars[i - 1] not in ("ь", "ъ"):
            continue

        if ch in _PAIRED_CONSONANTS:
            is_soft = nxt in _SOFTENING_VOWELS or nxt == "ь"
            if legacy_piper_hacks and ch == "р" and not is_soft and i == 0 and i < n - 1:
                # В моделях Piper (dmitri/denis) начальный твёрдый 'r' («рвань», «рыба», «рука»)
                # часто смазывается или звучит картаво; удвоение 'rr' именно в начале слова
                # даёт чёткий русский вибрант без эпентезы («подыгарал», «доборотное») после согласных.
                # Для собственных обученных моделей этот костыль отключается.
                ipa_parts.append("rr")
            else:
                ipa_parts.append(_CONS_SOFT_IPA[ch] if is_soft else _CONS_HARD_IPA[ch])
        elif ch in _CONS_HARD_IPA:
            ipa_parts.append(_CONS_HARD_IPA[ch])

    return "".join(ipa_parts)


def russian_text_to_ipa(text: str, *, legacy_piper_hacks: bool = True) -> str:
    """Преобразует акцентуированное русское предложение в IPA-строку для Piper VITS.

    При legacy_piper_hacks=True расставляются синтетические синтагматические запятые
    в длинных фразах (>= 6 слов) для сглаживания темпа готовых моделей dmitri/denis.
    Для собственных обученных моделей (legacy_piper_hacks=False) пунктуация сохраняется без вставок.
    """
    if not text:
        return ""

    # Повторяющееся «да-да» и составные слова с дефисом («Гришка-Фонарь», «что-то»):
    # обычный дефис '-' отсутствует в обучающем словаре Piper (cos=1.0), поэтому его нельзя
    # передавать в модель — заменяем внутрисловный дефис на пробел (для «да-да» с паузой ', ').
    normalized = re.sub(r"(?i)(?<=[А-Яа-яЁё+])-(?=[А-Яа-яЁё+])", " ", text)
    raw_tokens: list[str] = [m.group(0) for m in _TOKEN_RE.finditer(normalized)]
    word_positions: list[int] = [
        idx for idx, tok in enumerate(raw_tokens)
        if any("а" <= c.lower() <= "я" or c.lower() == "ё" for c in tok)
    ]

    # Для длинных фраз без внутренней пунктуации (>= 6 слов) в режиме legacy_piper_hacks определяем позиции
    # лёгких синтагматических микропауз (',' в IPA), чтобы слова у dmitri/denis не сливались в единый поток.
    comma_after_raw_idx: set[int] = set()
    if legacy_piper_hacks and len(word_positions) >= 6:
        since_comma = 0
        total_w = len(word_positions)
        for wi, r_idx in enumerate(word_positions):
            w_low = _strip_stress_lower(raw_tokens[r_idx])
            rem = total_w - wi
            has_punct_before = False
            if wi > 0:
                prev_r = word_positions[wi - 1]
                for mid in range(prev_r + 1, r_idx):
                    if any(c in ",.!?;:—–" for c in raw_tokens[mid]):
                        has_punct_before = True
                        break
            if has_punct_before:
                since_comma = 0

            if wi > 0 and not has_punct_before and rem >= 2:
                prev_r = word_positions[wi - 1]
                prev_low = _strip_stress_lower(raw_tokens[prev_r])
                if not _looks_like_modifier(prev_low):
                    if since_comma >= 3 and w_low in _SYNTAGM_STARTERS:
                        comma_after_raw_idx.add(prev_r)
                        since_comma = 0
                    elif since_comma >= 4 and w_low not in _ENCLITIC_PARTICLES:
                        comma_after_raw_idx.add(prev_r)
                        since_comma = 0
            since_comma += 1

    next_word_first: dict[int, str] = {}
    is_last_word_idx = word_positions[-1] if word_positions else -1
    for wi in range(len(word_positions) - 1):
        cur_r = word_positions[wi]
        nxt_r = word_positions[wi + 1]
        sep_punct = any(
            any(c in ",.!?;:—–" for c in raw_tokens[m])
            for m in range(cur_r + 1, nxt_r)
        )
        if not sep_punct:
            nxt_low = _strip_stress_lower(raw_tokens[nxt_r])
            if nxt_low:
                next_word_first[cur_r] = nxt_low[0]

    out: list[str] = []
    for idx, tok in enumerate(raw_tokens):
        if tok.isspace():
            if out and not out[-1].endswith(" "):
                out.append(" ")
            continue
        if any("а" <= c.lower() <= "я" or c.lower() == "ё" for c in tok):
            w_low = _strip_stress_lower(tok)
            has_next_in_clause = idx in next_word_first and idx not in comma_after_raw_idx
            # Не снимаем ударение с повторяющегося «Да да!» (из «Да-да!»).
            same_as_next = False
            if has_next_in_clause:
                nxt_pos = next((r for r in word_positions if r > idx), -1)
                if nxt_pos >= 0 and _strip_stress_lower(raw_tokens[nxt_pos]) == w_low:
                    same_as_next = True
            is_clitic = (
                w_low in _UNSTRESSED_CLITICS
                and not same_as_next
                and idx != is_last_word_idx
                and (has_next_in_clause or w_low in _ENCLITIC_PARTICLES)
            )
            out.append(
                _word_to_ipa(
                    tok,
                    is_clitic=is_clitic,
                    next_word_first_char=next_word_first.get(idx, ""),
                    legacy_piper_hacks=legacy_piper_hacks,
                )
            )
            if idx in comma_after_raw_idx or (same_as_next and w_low == "да"):
                out.append(",")
        elif tok[0].isascii() and tok[0].isalpha():
            # Редкие латинские вставки передаём нижним регистром как базовые символы.
            out.append(tok.lower())
        else:
            # Ведущую пунктуацию (например, диалоговое тире «— Ослеп!») до первого слова
            # отбрасываем, чтобы ведущая запятая в IPA не давала лишний призвук перед репликой.
            if not out:
                continue
            # Пунктуация: тире и многоточие нормализуем к знакам из phoneme_id_map Piper,
            # а необученный дефис '-' удаляем.
            cleaned_p = tok.replace("…", ".").replace("—", ",").replace("–", ",").replace("-", "")
            if not cleaned_p:
                continue
            # Не дублируем запятую от диалогового тире сразу после «.», «!» или «?» («? — гаркнул»).
            prev_non_space = "".join(out).rstrip()
            if cleaned_p == "," and prev_non_space and prev_non_space[-1] in ".!?,;:":
                continue
            out.append(cleaned_p)
    return "".join(out).strip()


_IPA_VOWEL_CHARS = frozenset("aɑeɛiɪoɵuʌy")
_IPA_PUNCT_END = frozenset(",.!?;:")


def _ipa_token_stats(tok: str) -> tuple[int, bool]:
    """Возвращает (число значимых фонем в IPA-токене, наличие гласной)."""
    count = 0
    has_vowel = False
    for ch in tok:
        if ch.isalpha() and ch != "ʲ":
            count += 1
            if ch in _IPA_VOWEL_CHARS:
                has_vowel = True
    return count, has_vowel


def ipa_to_phoneme_ids(
    ipa_text: str,
    phoneme_id_map: Mapping[str, Sequence[int]],
    *,
    legacy_piper_hacks: bool = True,
) -> list[int]:
    """Кодирует IPA-строку в массив phoneme_ids формата Piper (BOS + PAD + символы с PAD + EOS).

    В режиме legacy_piper_hacks=True между словами добавляется адаптивная микропауза
    (дополнительные PAD-токены после пробела) для готовых моделей dmitri/denis.
    Для собственных моделей (legacy_piper_hacks=False) используется канонический 1 PAD.
    """
    bos_ids = list(phoneme_id_map.get("^", [1]))
    eos_ids = list(phoneme_id_map.get("$", [2]))
    pad_ids = list(phoneme_id_map.get("_", [0]))
    space_ids = phoneme_id_map.get(" ")

    ids: list[int] = []
    ids.extend(bos_ids)
    ids.extend(pad_ids)

    # Ведущий пробел после BOS переводит первый звук сегмента в естественный межсловный контекст Piper:
    # без него в модели ru_RU-denis-medium начальные глухие согласные («с», «ф», «щ», «х»)
    # сразу после запятой или в начале фразы затухают в 3-4 раза.
    stripped = ipa_text.strip()
    if stripped and space_ids is not None:
        ids.extend(int(x) for x in space_ids)
        ids.extend(pad_ids)

    tokens = stripped.split(" ") if stripped else []
    for ti, tok in enumerate(tokens):
        for ch in tok:
            mapped = phoneme_id_map.get(ch)
            if mapped is None:
                continue
            ids.extend(int(x) for x in mapped)
            ids.extend(pad_ids)

        if ti < len(tokens) - 1 and space_ids is not None:
            nxt = tokens[ti + 1]
            ids.extend(int(x) for x in space_ids)

            l1, v1 = _ipa_token_stats(tok)
            l2, v2 = _ipa_token_stats(nxt)
            ends_with_punct = bool(tok) and tok[-1] in _IPA_PUNCT_END

            if not legacy_piper_hacks:
                # Для собственных обученных моделей используем канонический одиночный PAD после пробела.
                pad_repeats = 1
            elif ends_with_punct or (l1 <= 1 and not v1):
                # После знака препинания и после однофонемных бесслоговых предлогов («в», «с», «к»)
                # оставляем стандартный одиночный PAD, чтобы не разрывать фонетическую связку.
                pad_repeats = 1
            elif (l1 <= 4 and l2 <= 4) or (l1 <= 2 and v1) or (l2 <= 2 and v2):
                # Стык коротких слов (например, «он был тут и всё»): 3 PAD дают отчётливую
                # микропаузу (+50..75 мс) без искажения интонации предложения.
                pad_repeats = 3
            else:
                # Обычный межсловный пробел: 2 PAD добавляют мягкий воздух (+20..35 мс).
                pad_repeats = 2

            for _ in range(pad_repeats):
                ids.extend(pad_ids)

    ids.extend(eos_ids)
    return ids


def text_to_piper_ids(
    accented_ru_text: str,
    phoneme_id_map: Mapping[str, Sequence[int]],
    *,
    legacy_piper_hacks: bool = True,
) -> list[int]:
    """Полный пайплайн: русский текст с '+' -> IPA -> массив phoneme_ids для ONNX-инференса."""
    ipa = russian_text_to_ipa(accented_ru_text, legacy_piper_hacks=legacy_piper_hacks)
    if not ipa:
        return []
    return ipa_to_phoneme_ids(ipa, phoneme_id_map, legacy_piper_hacks=legacy_piper_hacks)
