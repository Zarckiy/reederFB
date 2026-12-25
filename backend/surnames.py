"""Общий словарь имён и фамилий (ru_surnames.tsv) с автосклонением и контекстным детектором.

Обеспечивает единое, 100% офлайн-распознавание фамилий и имён собственных для Windows и Android:
- хранит записи компактно по основе (лемме):
  лемма<TAB>stress_pos<TAB>yo_pos<TAB>declension<TAB>case_mode
- автоматически разворачивает основу во все падежные формы мужского, женского и множественного числа
  (типы: ov, in, skiy, oy, masc, fem, none);
- различает омонимичные фамилии и обычные слова по регистру и левому/правому контексту
  (инициалы «А. С.», звания/обращения «капитан», «мистер», «доктор», личные имена «Сергей Волков» ->
  «В+олков», но «стая волков» остаётся без вмешательства);
- атомарно сохраняет models/ru_surnames.tsv и автоматически зеркалирует его в Android assets.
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

from .config import ANDROID_SURNAMES_PATH, SURNAMES_PATH, USER_SURNAMES_PATH
from .stress_dict import RUSSIAN_VOWELS, format_word_with_stress, parse_eh_positions

VALID_DECLENSIONS = ("ov", "in", "skiy", "oy", "masc", "fem", "none")
VALID_CASE_MODES = ("any", "cap")

_WORD_SPAN_RE = re.compile(r"[А-Яа-яЁё+\-]+")
_CLEAN_WORD_RE = re.compile(r"[^а-яё]")
_SENTENCE_END_RE = re.compile(r"[.!?…\n\r]")
_CLAUSE_BREAK_RE = re.compile(r"[.,!?;:()\[\]«»\"—–\n\r]")

# Звания, обращения и титулы (в разных падежах), указывающие на фамилию справа.
TITLE_MARKERS: set[str] = {
    "господин", "господина", "господину", "господином", "господине", "госпожа", "госпожи", "госпоже", "госпожу", "госпожой",
    "товарищ", "товарища", "товарищу", "товарищем", "гражданин", "гражданина", "гражданка", "гражданки",
    "мистер", "мистера", "мистеру", "мистером", "миссис", "мисс", "сэр", "сэра", "сэру", "сэром",
    "леди", "лорд", "лорда", "лорду", "лордом", "герцог", "герцога", "барон", "барона", "баронесса",
    "князь", "князя", "князю", "князем", "княгиня", "княгини", "граф", "графа", "графу", "графом", "графиня",
    "доктор", "доктора", "доктору", "доктором", "профессор", "профессора", "профессору", "профессором",
    "академик", "академика", "инспектор", "инспектора", "комиссар", "комиссара", "детектив", "детектива",
    "капитан", "капитана", "капитану", "капитаном", "майор", "майора", "майору", "майором",
    "подполковник", "подполковника", "полковник", "полковника", "полковнику", "генерал", "генерала", "генералу",
    "лейтенант", "лейтенанта", "сержант", "сержанта", "старшина", "адмирал", "адмирала", "маршал", "маршала",
    "отец", "отца", "отцу", "отцом", "брат", "брата", "дядя", "дяди", "дяде", "дядю", "тётя", "тетя", "тёти", "тети",
    "пан", "пана", "пани", "дон", "дона", "донья", "сеньор", "сеньора", "месье", "мадам", "мадемуазель", "фрау", "герр",
}

# Основы популярных личных имён (для распознавания пары «Имя + Фамилия» в любых падежах).
FIRST_NAME_STEMS: tuple[str, ...] = (
    "иван", "серге", "александр", "дмитри", "андре", "алексе", "михаил", "никола", "петр", "пётр",
    "павл", "павел", "владимир", "виктор", "евгени", "роман", "игор", "олег", "максим", "борис",
    "васили", "григори", "федор", "фёдор", "константин", "антон", "денис", "артем", "артём",
    "кирилл", "юрий", "юри", "валери", "витали", "георги", "иль", "леонид", "степан", "тимофе",
    "яков", "вадим", "станислав", "вячеслав", "ярослав", "руслан", "тимур", "эдуард", "аркади",
    "семён", "семен", "матве", "никит", "даниил", "данил", "егор", "глеб", "филипп",
    "анн", "елен", "мари", "ольг", "наталь", "натали", "татьян", "ирин", "светлан", "екатерин",
    "вер", "надежд", "любов", "софь", "софи", "дарь", "алис", "полин", "юли", "галин", "ларис",
    "марин", "людмил", "валентин", "тамар", "нине", "нин", "алл", "инн", "ксен", "оксан", "диан",
    "виктор", "анастаси", "варвар", "лиди", "зо", "раис", "евгени", "кристин", "марф",
    "гарри", "шерлок", "эраст", "джон", "джейн", "артур", "генри", "чарльз", "уильям", "роберт",
    "джеймс", "томас", "ричард", "эдвард", "фред", "джордж", "дэвид", "майкл", "питер", "пол",
)

# Выверенный стартовый словарь частых русских, «ё»-фамилий и известных книжных фамилий.
# Формат кортежа: (lemma, stress_pos, yo_pos, declension, case_mode)
DEFAULT_SURNAMES: list[tuple[str, int, int, str, str]] = [
    # --- Фамилии с буквой «ё» (в книгах часто пишутся через «е», режим any) ---
    ("королев", 5, 5, "ov", "any"),
    ("соловьев", 6, 6, "ov", "any"),
    ("воробьев", 6, 6, "ov", "any"),
    ("киселев", 5, 5, "ov", "any"),
    ("ковалев", 5, 5, "ov", "any"),
    ("пономарев", 7, 7, "ov", "any"),
    ("журавлев", 6, 6, "ov", "any"),
    ("семенов", 3, 3, "ov", "any"),
    ("федоров", 1, 1, "ov", "any"),
    ("алешин", 2, 2, "in", "any"),
    ("снегирев", 6, 6, "ov", "any"),
    ("муравьев", 6, 6, "ov", "any"),
    ("гурьев", 1, -1, "ov", "any"),
    ("ершов", 3, -1, "ov", "any"),
    ("чернышев", 6, 6, "ov", "any"),
    ("горбачев", 6, 6, "ov", "any"),
    ("хрущев", 4, 4, "ov", "any"),
    ("брежнев", 2, -1, "ov", "any"),
    ("лихачев", 5, 5, "ov", "any"),
    ("пугачев", 5, 5, "ov", "any"),
    ("грачев", 4, 4, "ov", "any"),
    ("ткачев", 4, 4, "ov", "any"),
    ("сычев", 3, 3, "ov", "any"),
    ("богачев", 5, 5, "ov", "any"),
    ("шевелев", 5, 5, "ov", "any"),
    ("шмелев", 4, 4, "ov", "any"),
    ("жигулев", 5, 5, "ov", "any"),
    ("кошелев", 1, -1, "ov", "any"),
    ("лебедев", 1, -1, "ov", "any"),
    ("медведев", 4, -1, "ov", "any"),
    ("яковлев", 0, -1, "ov", "any"),
    ("васильев", 3, -1, "ov", "any"),
    ("николаев", 5, -1, "ov", "any"),
    ("алексеев", 5, -1, "ov", "any"),
    ("андреев", 4, -1, "ov", "any"),
    ("сергеев", 4, -1, "ov", "any"),
    ("матвеев", 4, -1, "ov", "any"),
    ("тимофеев", 5, -1, "ov", "any"),
    ("дмитриев", 2, -1, "ov", "any"),
    ("григорьев", 4, -1, "ov", "any"),
    ("артемьев", 3, -1, "ov", "any"),
    ("савельев", 3, -1, "ov", "any"),
    ("захаров", 3, -1, "ov", "any"),
    ("макаров", 3, -1, "ov", "any"),
    ("назаров", 3, -1, "ov", "any"),
    ("романов", 3, -1, "ov", "any"),
    ("степанов", 4, -1, "ov", "any"),
    ("богданов", 4, -1, "ov", "any"),
    ("миронов", 3, -1, "ov", "any"),
    ("антонов", 3, -1, "ov", "any"),
    ("абрамов", 3, -1, "ov", "any"),
    ("сидоров", 1, -1, "ov", "any"),
    ("тихонов", 1, -1, "ov", "any"),
    ("никонов", 1, -1, "ov", "any"),
    ("карпов", 1, -1, "ov", "any"),
    ("власов", 2, -1, "ov", "any"),
    ("громов", 2, -1, "ov", "any"),
    ("климов", 2, -1, "ov", "any"),
    ("крылов", 4, -1, "ov", "any"),
    ("фролов", 4, -1, "ov", "any"),
    ("быков", 1, -1, "ov", "any"),
    ("жуков", 1, -1, "ov", "any"),
    ("титов", 3, -1, "ov", "any"),
    ("попов", 3, -1, "ov", "any"),
    ("смирнов", 5, -1, "ov", "any"),
    ("кузнецов", 6, -1, "ov", "any"),
    ("петров", 4, -1, "ov", "any"),
    ("иванов", 4, -1, "ov", "any"),
    ("соколов", 5, -1, "ov", "any"),
    ("михайлов", 3, -1, "ov", "any"),
    ("новиков", 1, -1, "ov", "any"),
    ("павлов", 1, -1, "ov", "any"),
    ("головин", 5, -1, "in", "any"),
    ("виноградов", 6, -1, "ov", "any"),
    ("ефимов", 2, -1, "ov", "any"),
    ("герасимов", 3, -1, "ov", "any"),
    ("давыдов", 3, -1, "ov", "any"),
    ("беляев", 3, -1, "ov", "any"),
    ("тарасов", 3, -1, "ov", "any"),
    ("комаров", 5, -1, "ov", "any"),
    ("баранов", 3, -1, "ov", "any"),
    ("куликов", 5, -1, "ov", "any"),
    ("бобров", 4, -1, "ov", "any"),
    ("чистяков", 6, -1, "ov", "any"),
    ("поляков", 5, -1, "ov", "any"),
    ("цветков", 5, -1, "ov", "any"),
    ("данилов", 3, -1, "ov", "any"),
    ("борисов", 3, -1, "ov", "any"),
    ("осипов", 0, -1, "ov", "any"),
    ("марков", 1, -1, "ov", "any"),
    ("белоусов", 4, -1, "ov", "any"),
    ("суворов", 3, -1, "ov", "any"),
    ("кутузов", 3, -1, "ov", "any"),
    ("лермонтов", 1, -1, "ov", "any"),
    ("некрасов", 4, -1, "ov", "any"),
    ("тургенев", 4, -1, "ov", "any"),
    ("чехов", 1, -1, "ov", "any"),
    ("булгаков", 4, -1, "ov", "any"),
    ("шолохов", 1, -1, "ov", "any"),
    ("набоков", 3, -1, "ov", "any"),
    ("ахматова", 3, -1, "fem", "any"),
    ("цветаева", 4, -1, "fem", "any"),
    ("каренина", 3, -1, "fem", "any"),
    ("гоголь", 1, -1, "none", "any"),
    ("бальзак", 5, -1, "masc", "any"),
    # --- Омонимичные фамилии (режим cap — только как фамилия с заглавной / после имени или звания!) ---
    ("волков", 1, -1, "ov", "cap"),
    ("воронов", 1, -1, "ov", "cap"),
    ("морозов", 3, -1, "ov", "cap"),
    ("орлов", 3, -1, "ov", "cap"),
    ("зайцев", 1, -1, "ov", "cap"),
    ("белов", 3, -1, "ov", "cap"),
    ("козлов", 4, -1, "ov", "cap"),
    ("сорокин", 3, -1, "in", "cap"),
    ("гусев", 1, -1, "ov", "cap"),
    ("котов", 3, -1, "ov", "cap"),
    ("ермаков", 5, -1, "ov", "cap"),
    ("маслов", 1, -1, "ov", "cap"),
    ("владельцев", 4, -1, "ov", "cap"),
    ("кудряшов", 6, -1, "ov", "cap"),
    ("чернов", 4, -1, "ov", "cap"),
    ("рыбаков", 5, -1, "ov", "cap"),
    ("стрелков", 6, -1, "ov", "cap"),
    ("казаков", 5, -1, "ov", "cap"),
    ("судаков", 5, -1, "ov", "cap"),
    ("березин", 3, -1, "in", "cap"),
    ("калинин", 3, -1, "in", "cap"),
    ("рябинин", 3, -1, "in", "cap"),
    ("малинин", 3, -1, "in", "cap"),
    ("синицын", 3, -1, "in", "cap"),
    ("лисицын", 3, -1, "in", "cap"),
    ("волгин", 1, -1, "in", "cap"),
    # --- Фамилии на -ин/-ын ---
    ("пушкин", 1, -1, "in", "any"),
    ("есенин", 2, -1, "in", "any"),
    ("бунин", 1, -1, "in", "any"),
    ("куприн", 4, -1, "in", "any"),
    ("гагарин", 3, -1, "in", "any"),
    ("ленин", 1, -1, "in", "any"),
    ("сталин", 2, -1, "in", "any"),
    ("путин", 1, -1, "in", "any"),
    ("фандорин", 4, -1, "in", "any"),
    ("волошин", 3, -1, "in", "any"),
    ("никитин", 3, -1, "in", "any"),
    ("фомин", 3, -1, "in", "any"),
    ("ильин", 3, -1, "in", "any"),
    ("кузьмин", 5, -1, "in", "any"),
    ("савин", 1, -1, "in", "any"),
    ("лапин", 1, -1, "in", "any"),
    ("зябликов", 1, -1, "ov", "any"),
    ("раскольников", 4, -1, "ov", "any"),
    ("обломов", 3, -1, "ov", "any"),
    ("печорин", 3, -1, "in", "any"),
    ("онегин", 2, -1, "in", "any"),
    ("чацкий", 1, -1, "skiy", "any"),
    # --- Фамилии на -ский/-цкий и -ой ---
    ("достоевский", 5, -1, "skiy", "any"),
    ("чайковский", 4, -1, "skiy", "any"),
    ("маяковский", 4, -1, "skiy", "any"),
    ("островский", 4, -1, "skiy", "any"),
    ("чернышевский", 6, -1, "skiy", "any"),
    ("высоцкий", 3, -1, "skiy", "any"),
    ("бродский", 2, -1, "skiy", "any"),
    ("жуковский", 3, -1, "skiy", "any"),
    ("стругацкий", 5, -1, "skiy", "any"),
    ("болконский", 4, -1, "skiy", "any"),
    ("безухов", 3, -1, "ov", "any"),
    ("ростов", 4, -1, "ov", "cap"),
    ("толстой", 5, -1, "oy", "cap"),
    ("донской", 5, -1, "oy", "cap"),
    ("трубецкой", 7, -1, "oy", "any"),
    # --- Известные зарубежные и книжные фамилии/имена ---
    ("поттер", 1, -1, "masc", "any"),
    ("гарри", 1, -1, "none", "any"),
    ("гермиона", 5, -1, "fem", "any"),
    ("дамблдор", 1, -1, "masc", "any"),
    ("холмс", 1, -1, "masc", "any"),
    ("шерлок", 1, -1, "masc", "any"),
    ("ватсон", 1, -1, "masc", "any"),
    ("уотсон", 1, -1, "masc", "any"),
    ("толкин", 1, -1, "masc", "any"),
    ("арагорн", 4, -1, "masc", "any"),
    ("гэндальф", 1, -1, "masc", "any"),
    ("геральт", 1, -1, "masc", "any"),
    ("йеннифэр", 1, -1, "none", "any"),
    ("шекспир", 5, -1, "masc", "any"),
    ("моцарт", 1, -1, "masc", "any"),
    ("эйнштейн", 5, -1, "masc", "any"),
    ("ньютон", 2, -1, "masc", "any"),
    ("дарси", 1, -1, "none", "any"),
    ("дюма", 3, -1, "none", "any"),
    ("гюго", 3, -1, "none", "any"),
    ("шевченко", 4, -1, "none", "any"),
    ("бондаренко", 6, -1, "none", "any"),
    ("костенко", 4, -1, "none", "any"),
    ("кравченко", 2, -1, "none", "any"),
    ("савченко", 1, -1, "none", "any"),
    ("тютчев", 1, -1, "ov", "any"),
    ("фет", 1, -1, "masc", "cap"),
    ("блок", 2, -1, "masc", "cap"),
]


@dataclass(frozen=True)
class SurnameEntry:
    """Одна запись общего словаря имён и фамилий (строка ru_surnames.tsv)."""

    lemma: str
    stress_pos: int
    yo_pos: int = -1
    declension: str = "ov"
    case_mode: str = "any"
    eh_positions: tuple[int, ...] = ()

    def to_tsv_line(self) -> str:
        base = f"{self.lemma}\t{self.stress_pos}\t{self.yo_pos}\t{self.declension}\t{self.case_mode}"
        if self.eh_positions:
            return base + "\t" + ",".join(str(i) for i in self.eh_positions)
        return base

    def to_dict(self) -> dict[str, Any]:
        """Преобразует запись фамилии в JSON-совместимый словарь для API читалки."""
        return {
            "lemma": self.lemma,
            "stress_pos": self.stress_pos,
            "yo_pos": self.yo_pos,
            "declension": self.declension,
            "case_mode": self.case_mode,
            "eh_positions": list(self.eh_positions),
        }


def guess_declension(lemma: str) -> str:
    """Эвристически определяет тип склонения фамилии или имени по окончанию."""
    w = lemma.strip().lower()
    if not w:
        return "none"
    if w.endswith(("енко", "ко", "о", "и", "е", "у", "ю", "ы")):
        return "none"
    if w.endswith(("ов", "ев", "ёв")) and len(w) >= 4:
        return "ov"
    if w.endswith(("ова", "ева", "ёва")) and len(w) >= 5:
        return "fem"
    if w.endswith(("ин", "ын")) and len(w) >= 4:
        return "in"
    if w.endswith(("ский", "цкий")) and len(w) >= 6:
        return "skiy"
    if w.endswith(("ой", "ая")) and len(w) >= 5:
        return "oy" if w.endswith("ой") else "fem"
    if w.endswith(("а", "я")) and len(w) >= 3:
        return "fem"
    if w[-1] not in RUSSIAN_VOWELS and w[-1] not in ("ь", "ъ", "й"):
        return "masc"
    return "none"


def validate_surname(
    lemma: str,
    stress_pos: int,
    yo_pos: int = -1,
    declension: str = "ov",
    case_mode: str = "any",
    eh_positions: tuple[int, ...] | list[int] = (),
) -> SurnameEntry:
    """Проверяет и нормализует запись фамилии перед сохранением."""
    clean = lemma.strip().lower()
    if not clean or not re.fullmatch(r"[а-яё]+", clean):
        raise ValueError("Основа (лемма) должна состоять только из русских букв (а-я, ё).")

    if stress_pos < -1 or stress_pos >= len(clean):
        raise ValueError(f"Индекс ударения ({stress_pos}) выходит за пределы слова «{clean}».")
    if stress_pos >= 0 and clean[stress_pos] not in RUSSIAN_VOWELS:
        raise ValueError(f"Символ на позиции {stress_pos} («{clean[stress_pos]}») не является гласной.")

    if yo_pos < -1 or yo_pos >= len(clean):
        raise ValueError(f"Индекс «ё» ({yo_pos}) выходит за пределы слова «{clean}».")
    if yo_pos >= 0 and clean[yo_pos] not in ("е", "ё"):
        raise ValueError(f"Для замены на «ё» на позиции {yo_pos} должна стоять буква «е».")

    parsed_eh = parse_eh_positions(eh_positions)
    cleaned_eh: list[int] = []
    for pos in parsed_eh:
        if pos < 0 or pos >= len(clean):
            raise ValueError(f"Индекс замены «е» -> «э» ({pos}) выходит за пределы основы «{clean}».")
        if clean[pos] not in ("е", "э"):
            raise ValueError(f"Для замены на «э» на позиции {pos} должна стоять буква «е».")
        if pos == yo_pos:
            raise ValueError(f"Позиция {pos} не может одновременно заменяться на «ё» и «э».")
        cleaned_eh.append(pos)

    decl = declension.strip().lower()
    if decl not in VALID_DECLENSIONS:
        raise ValueError(f"Неизвестный тип склонения: {decl}. Допустимы: {', '.join(VALID_DECLENSIONS)}.")

    mode = case_mode.strip().lower()
    if mode not in VALID_CASE_MODES:
        raise ValueError(f"Неизвестный режим регистра: {mode}. Допустимы: any, cap.")

    return SurnameEntry(
        lemma=clean,
        stress_pos=int(stress_pos),
        yo_pos=int(yo_pos),
        declension=decl,
        case_mode=mode,
        eh_positions=tuple(cleaned_eh),
    )


def generate_inflections(entry: SurnameEntry) -> dict[str, str]:
    """Разворачивает основу фамилии/имени во все падежные формы (слово -> форма Silero с «+», «ё» и «э»).

    Алгоритм полностью идентичен методу expandSurnameFormsInto в Android RussianStressHelper.java.
    """
    forms: dict[str, str] = {}
    w = entry.lemma
    s = entry.stress_pos
    y = entry.yo_pos
    eh = entry.eh_positions
    decl = entry.declension

    def _add(plain: str, s_idx: int, y_idx: int, eh_pos: tuple[int, ...]) -> None:
        if not plain:
            return
        silero = format_word_with_stress(plain, s_idx, y_idx, eh_pos)
        forms[plain] = silero
        if "ё" in silero:
            plain_no_yo = plain.replace("ё", "е")
            if plain_no_yo not in forms:
                forms[plain_no_yo] = silero

    # Базовая форма всегда добавляется первой.
    _add(w, s, y, eh)

    if decl == "none":
        return forms

    if decl in ("ov", "in"):
        for suf in ("а", "у", "ым", "е", "ой", "ы", "ых", "ыми"):
            _add(w + suf, s, y, eh)
        return forms

    if decl == "skiy" and len(w) >= 4 and w.endswith(("ий", "ый")):
        stem = w[:-2]
        eh_stem = tuple(p for p in eh if p < len(stem))
        for suf in ("ий", "ого", "ому", "им", "ом", "ая", "ой", "ую", "ие", "их", "ими"):
            s_idx = s if s < len(stem) else len(stem)
            y_idx = y if y < len(stem) else -1
            _add(stem + suf, s_idx, y_idx, eh_stem)
        return forms

    if decl == "oy" and len(w) >= 4 and w.endswith("ой"):
        stem = w[:-2]
        eh_stem = tuple(p for p in eh if p < len(stem))
        stress_on_end = s >= len(stem)
        for suf in ("ой", "ого", "ому", "ым", "ом", "ая", "ую", "ые", "ых", "ыми"):
            s_idx = len(stem) if stress_on_end else s
            y_idx = y if y < len(stem) else -1
            _add(stem + suf, s_idx, y_idx, eh_stem)
        return forms

    if decl == "masc":
        for suf in ("а", "у", "ом", "ем", "е", "ы", "ов", "ам", "ами", "ах"):
            _add(w + suf, s, y, eh)
        return forms

    if decl == "fem" and len(w) >= 3 and w[-1] in ("а", "я"):
        stem = w[:-1]
        eh_stem = tuple(p for p in eh if p < len(stem))
        is_ya = w.endswith("я")
        stress_on_end = s >= len(stem)
        sufs = ("я", "и", "е", "ю", "ей", "ёй") if is_ya else ("а", "ы", "и", "е", "у", "ой", "ей")
        for suf in sufs:
            s_idx = len(stem) if stress_on_end else s
            y_idx = y if y < len(stem) else -1
            _add(stem + suf, s_idx, y_idx, eh_stem)
        return forms

    return forms


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_capitalized_name(token: str) -> bool:
    """Возвращает True, если слово начинается с заглавной русской буквы и не является короткой аббревиатурой."""
    if not token:
        return False
    first = token[0]
    if not ("А" <= first <= "Я" or first == "Ё"):
        return False
    # Исключаем короткие аббревиатуры КАПСОМ («КПП», «АСУ», «ИБП»).
    letters = [c for c in token if c.isalpha()]
    if len(letters) <= 4 and all(c.isupper() for c in letters):
        return False
    return True


def _is_name_or_title_marker(clean_word: str) -> bool:
    """Проверяет, является ли соседнее слово званием, обращением, инициалом или личным именем."""
    if not clean_word:
        return False
    if len(clean_word) == 1:
        # Одиночная буква («А. С. Пушкин») — инициал.
        return True
    if clean_word in TITLE_MARKERS:
        return True
    if len(clean_word) >= 3:
        for stem in FIRST_NAME_STEMS:
            if clean_word.startswith(stem):
                return True
    return False


class SharedSurnameDictionary:
    """Потокобезопасный менеджер общего словаря имён и фамилий (Windows + Android).

    Поддерживает два слоя:
    1. Базовый общий словарь `models/ru_surnames.tsv` (зеркалируется в Android assets).
    2. Персональный локальный слой `data/user_surnames.tsv` (редактируется прямо из читалки,
       не затрагивает базовый файл и имеет высший приоритет при подстановке ударений).
    """

    def __init__(
        self,
        primary_path: Path = SURNAMES_PATH,
        android_mirror_path: Path = ANDROID_SURNAMES_PATH,
        user_path: Path = USER_SURNAMES_PATH,
    ) -> None:
        self._primary_path = primary_path
        self._android_mirror_path = android_mirror_path
        self._user_path = user_path
        self._lock = threading.RLock()
        self._entries: dict[str, SurnameEntry] = {}
        # Развёрнутый индекс базового словаря: clean_form -> (silero_form, case_mode, lemma)
        self._expanded: dict[str, tuple[str, str, str]] = {}
        self._loaded_mtime_ns: int = -1
        # Персональный пользовательский слой из data/user_surnames.tsv (высший приоритет).
        self._user_entries: dict[str, SurnameEntry] = {}
        self._user_expanded: dict[str, tuple[str, str, str]] = {}
        self._user_mtime_ns: int = -1

    @staticmethod
    def _build_expanded_map(entries: dict[str, SurnameEntry]) -> dict[str, tuple[str, str, str]]:
        """Разворачивает словарь лемм в индекс всех падежных словоформ."""
        expanded: dict[str, tuple[str, str, str]] = {}
        for entry in entries.values():
            for form_plain, form_silero in generate_inflections(entry).items():
                # Приоритет у точного совпадения леммы.
                if form_plain not in expanded or form_plain == entry.lemma:
                    expanded[form_plain] = (form_silero, entry.case_mode, entry.lemma)
        return expanded

    @staticmethod
    def _parse_tsv_file(path: Path) -> dict[str, SurnameEntry]:
        """Считывает и валидирует записи фамилий из TSV-файла."""
        loaded: dict[str, SurnameEntry] = {}
        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                try:
                    entry = validate_surname(
                        lemma=parts[0],
                        stress_pos=int(parts[1].strip()),
                        yo_pos=int(parts[2].strip()) if len(parts) >= 3 else -1,
                        declension=parts[3].strip() if len(parts) >= 4 else "ov",
                        case_mode=parts[4].strip() if len(parts) >= 5 else "any",
                        eh_positions=parse_eh_positions(parts[5]) if len(parts) >= 6 else (),
                    )
                    loaded[entry.lemma] = entry
                except (ValueError, IndexError):
                    continue
        return loaded

    def _ensure_initialized_locked(self) -> None:
        if not self._primary_path.is_file():
            if self._android_mirror_path.is_file():
                self._primary_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self._android_mirror_path, self._primary_path)
            else:
                self._entries = {
                    row[0]: validate_surname(*row)
                    for row in DEFAULT_SURNAMES
                }
                self._rebuild_index_locked()
                self._persist_locked()

    def _rebuild_index_locked(self) -> None:
        self._expanded = self._build_expanded_map(self._entries)

    def _reload_user_if_needed_locked(self) -> None:
        """Перечитывает персональный файл data/user_surnames.tsv при изменении его mtime."""
        if not self._user_path.is_file():
            if self._user_entries or self._user_mtime_ns != -1:
                self._user_entries = {}
                self._user_expanded = {}
                self._user_mtime_ns = -1
            return

        stat = self._user_path.stat()
        if stat.st_mtime_ns == self._user_mtime_ns:
            return

        self._user_entries = self._parse_tsv_file(self._user_path)
        self._user_expanded = self._build_expanded_map(self._user_entries)
        self._user_mtime_ns = stat.st_mtime_ns

    def _reload_if_needed_locked(self) -> None:
        self._ensure_initialized_locked()
        if not self._primary_path.is_file():
            self._entries = {}
            self._expanded = {}
            self._loaded_mtime_ns = -1
        else:
            stat = self._primary_path.stat()
            if stat.st_mtime_ns != self._loaded_mtime_ns or not self._entries:
                self._entries = self._parse_tsv_file(self._primary_path)
                self._rebuild_index_locked()
                self._loaded_mtime_ns = stat.st_mtime_ns
        # Всегда держим в актуальном состоянии персональный пользовательский слой.
        self._reload_user_if_needed_locked()

    def _persist_locked(self) -> None:
        self._primary_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(e.to_tsv_line() for e in self._entries.values()) + "\n"

        fd, tmp_name = tempfile.mkstemp(
            prefix=".ru_surnames_",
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
        if self._android_mirror_path.parent.exists():
            self._android_mirror_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._primary_path, self._android_mirror_path)

    def sync_to_android(self) -> bool:
        with self._lock:
            self._ensure_initialized_locked()
            if not self._primary_path.is_file():
                return False
            self._android_mirror_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._primary_path, self._android_mirror_path)
            return True

    def list_all(self, query: str = "") -> list[SurnameEntry]:
        q = query.strip().lower()
        with self._lock:
            self._reload_if_needed_locked()
            items = list(self._entries.values())
        if q:
            exact = [e for e in items if e.lemma == q]
            prefix = [e for e in items if e.lemma != q and e.lemma.startswith(q)]
            substr = [e for e in items if not e.lemma.startswith(q) and q in e.lemma]
            return exact + prefix + substr
        return items

    def get_by_lemma(self, lemma: str) -> SurnameEntry | None:
        key = lemma.strip().lower()
        with self._lock:
            self._reload_if_needed_locked()
            return self._entries.get(key)

    def lookup_form(self, word: str) -> tuple[str, str, str] | None:
        """Ищет словоформу сначала в персональном слое, затем в базовом словаре.

        Возвращает кортеж (silero_form, case_mode, lemma) или None.
        """
        key = _CLEAN_WORD_RE.sub("", word.strip().lower())
        with self._lock:
            self._reload_if_needed_locked()
            hit = self._user_expanded.get(key)
            if hit is not None:
                return hit
            return self._expanded.get(key)

    def lookup_with_source(self, word: str) -> tuple[str, str, str, str] | None:
        """Ищет словоформу с указанием источника ('user' или 'base')."""
        key = _CLEAN_WORD_RE.sub("", word.strip().lower())
        with self._lock:
            self._reload_if_needed_locked()
            hit = self._user_expanded.get(key)
            if hit is not None:
                return (hit[0], hit[1], hit[2], "user")
            hit = self._expanded.get(key)
            if hit is not None:
                return (hit[0], hit[1], hit[2], "base")
            return None

    def list_user_entries(self) -> list[SurnameEntry]:
        """Возвращает список персональных фамилий из локального файла data/user_surnames.tsv."""
        with self._lock:
            self._reload_user_if_needed_locked()
            return list(self._user_entries.values())

    def save_user_entries(self, raw_entries: list[dict[str, Any]]) -> list[SurnameEntry]:
        """Полностью сохраняет персональный список фамилий в data/user_surnames.tsv.

        Базовый файл models/ru_surnames.tsv при этом не изменяется.
        """
        validated: dict[str, SurnameEntry] = {}
        for item in raw_entries:
            lemma = str(item.get("lemma", "")).strip()
            if not lemma:
                continue
            entry = validate_surname(
                lemma=lemma,
                stress_pos=int(item.get("stress_pos", -1)),
                yo_pos=int(item.get("yo_pos", -1)),
                declension=str(item.get("declension", "ov")).strip() or "ov",
                case_mode=str(item.get("case_mode", "any")).strip() or "any",
                eh_positions=parse_eh_positions(item.get("eh_positions")),
            )
            validated[entry.lemma] = entry

        with self._lock:
            self._user_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [e.to_tsv_line() for e in validated.values()]
            payload = ("\n".join(lines) + "\n") if lines else ""

            fd, tmp_name = tempfile.mkstemp(
                prefix=".user_surnames_",
                suffix=".tmp",
                dir=str(self._user_path.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmp_fh:
                    tmp_fh.write(payload)
                os.replace(tmp_name, self._user_path)
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)

            self._user_entries = validated
            self._user_expanded = self._build_expanded_map(self._user_entries)
            self._user_mtime_ns = self._user_path.stat().st_mtime_ns
            return list(self._user_entries.values())

    def upsert(
        self,
        lemma: str,
        stress_pos: int,
        yo_pos: int = -1,
        declension: str = "ov",
        case_mode: str = "any",
        eh_positions: tuple[int, ...] | list[int] = (),
    ) -> tuple[SurnameEntry, bool]:
        entry = validate_surname(lemma, stress_pos, yo_pos, declension, case_mode, eh_positions)
        with self._lock:
            self._reload_if_needed_locked()
            created = entry.lemma not in self._entries
            self._entries[entry.lemma] = entry
            self._rebuild_index_locked()
            self._persist_locked()
            return entry, created

    def delete(self, lemma: str) -> bool:
        key = lemma.strip().lower()
        with self._lock:
            self._reload_if_needed_locked()
            if key not in self._entries:
                return False
            del self._entries[key]
            self._rebuild_index_locked()
            self._persist_locked()
            return True

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            self._reload_if_needed_locked()
            lemmas = len(self._entries)
            forms = len(self._expanded)
        h_win = _file_sha256(self._primary_path)
        h_and = _file_sha256(self._android_mirror_path)
        return {
            "lemmas": lemmas,
            "expanded_forms": forms,
            "primary_path": str(self._primary_path),
            "android_mirror_path": str(self._android_mirror_path),
            "synced": bool(h_win and h_and and h_win == h_and),
        }

    def apply_to_text(self, text: str) -> str:
        """Применяет словарь фамилий с учётом регистра, инициалов, званий и личных имён.

        Вызывается ДО приведения текста к нижнему регистру, чтобы сохранить сигнал заглавной буквы.
        """
        if not text:
            return text

        with self._lock:
            self._reload_if_needed_locked()
            if not self._user_expanded and not self._expanded:
                return text

            matches = list(_WORD_SPAN_RE.finditer(text))
            if not matches:
                return text

            cleans = [_CLEAN_WORD_RE.sub("", m.group(0).lower()) for m in matches]
            out_parts: list[str] = []
            cursor = 0

            for idx, m in enumerate(matches):
                start, end = m.span()
                out_parts.append(text[cursor:start])
                token = m.group(0)
                clean = cleans[idx]

                # Слова с уже проставленным «+» не трогаем.
                if "+" in token or "-" in token:
                    out_parts.append(token)
                    cursor = end
                    continue

                # Персональный слой пользователя всегда имеет приоритет над базовым словарём.
                hit = self._user_expanded.get(clean)
                if hit is None:
                    hit = self._expanded.get(clean)
                if hit is None:
                    out_parts.append(token)
                    cursor = end
                    continue

                silero_form, case_mode, _lemma = hit
                if case_mode == "any":
                    out_parts.append(silero_form)
                    cursor = end
                    continue

                # Для омонимичных фамилий (mode == "cap") проверяем регистр и окружение.
                if not _is_capitalized_name(token):
                    out_parts.append(token)
                    cursor = end
                    continue

                gap_before = text[matches[idx - 1].end() : start] if idx > 0 else text[:start]
                is_sentence_start = (idx == 0) or bool(_SENTENCE_END_RE.search(gap_before))
                # Учитываем случай инициалов перед фамилией («А. С. Волков» — точка после 1-буквенного инициала!).
                prev_is_initial = idx > 0 and len(cleans[idx - 1]) == 1 and _is_capitalized_name(matches[idx - 1].group(0))
                if prev_is_initial:
                    is_sentence_start = False

                has_prev_marker = False
                if idx > 0 and (prev_is_initial or not _CLAUSE_BREAK_RE.search(gap_before)):
                    has_prev_marker = prev_is_initial or _is_name_or_title_marker(cleans[idx - 1])

                has_next_marker = False
                if idx + 1 < len(matches):
                    gap_after = text[end : matches[idx + 1].start()]
                    if not _CLAUSE_BREAK_RE.search(gap_after):
                        next_tok = matches[idx + 1].group(0)
                        if _is_capitalized_name(next_tok) and _is_name_or_title_marker(cleans[idx + 1]):
                            has_next_marker = True

                if (not is_sentence_start) or has_prev_marker or has_next_marker:
                    out_parts.append(silero_form)
                else:
                    out_parts.append(token)

                cursor = end

            out_parts.append(text[cursor:])
            return "".join(out_parts)


# Глобальный экземпляр общего словаря фамилий и имён (Windows + Android).
shared_surnames = SharedSurnameDictionary()
