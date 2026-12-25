"""Модуль контурного просодического акцентирования речи для reederFB (Windows).

Обеспечивает естественное, выразительное интонирование знаков «!», «?», «?!» и «…»
поверх синтеза Silero v5 без грубых ступенчатых SSML-искажений:
- различает русские типы вопросов (Брызгунова ИК-2 со специальным вопросительным словом
  в начале фразы и ИК-3 без вопросительного слова — плавный восходящий контур к концу);
- выделяет восклицания «!» дугообразным контуром тона (ИК-5/6), относительной энергией
  (+2..+2.8 дБ), мягким подъёмом чёткости на 2.8 кГц и микропаузой вдоха;
- обрабатывает «?!» / «!?» как сочетание энергии восклицания и восходящего тона;
- оформляет многоточие «…» / «...» плавным затуханием и деликатным замедлением хвоста;
- использует чистый временной алгоритм WSOLA pitch-contour (выравнивание фазы по корреляции),
  который полностью идентично портирован в Android VoiceDspProcessor.java.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .audio_utils import _biquad_lowshelf, _biquad_peaking

try:
    from scipy.signal import sosfilt
except ImportError:  # pragma: no cover
    sosfilt = None

IntonationType = Literal["plain", "excl", "quest_yesno", "quest_wh", "excl_quest", "ellipsis"]
SpeechRole = Literal["narration", "speech", "remark"]

# Вопросительные слова и сочетания русского языка для определения специального вопроса (ИК-2).
# Важно: «разве» и «неужели» в русской фонетике относятся к да/нет-вопросам (ИК-3),
# а неопределённые местоимения «что-то/чтото», «кто-то/ктото» и т.п. исключаются.
_WH_WORDS: set[str] = {
    "кто", "кого", "кому", "кем", "ком",
    "что", "чего", "чему", "чем", "чём",
    "где", "куда", "откуда", "когда", "почему", "зачем", "отчего",
    "как", "сколько", "насколько", "почём", "почем",
    "какой", "какая", "какое", "какие", "какого", "какому", "каким", "какую", "каких",
    "чей", "чья", "чьё", "чье", "чьи", "чьего", "чьей",
    "который", "которая", "которое", "которые",
}
_INDEFINITE_WH_WORDS: set[str] = {
    "чтото", "ктото", "гдето", "кудато", "откудато", "когдато", "почемуто", "зачемто",
    "както", "сколькото", "какойто", "какаято", "какоето", "какието", "чейто",
    "чтонибудь", "ктонибудь", "гденибудь", "куданибудь", "когданибудь", "какнибудь", "какойнибудь",
    "чтолибо", "ктолибо", "гделибо", "кудалибо", "когдалибо", "каклибо", "какойлибо",
}

_FIRST_WORD_RE = re.compile(r"[а-яё]+(?:-[а-яё]+)?", re.IGNORECASE)
_HAS_INTONATION_MARK_RE = re.compile(r"[!?…]|\.{3}")
_LEADING_DIALOGUE_DASH_RE = re.compile(r"^\s*[—–]\s+")

# Разделитель сегментов внутри абзаца (синхронизирован с Android SileroJitEngine.java).
_PAUSE_SPLIT_RE = re.compile(
    r"([.!?…]+\s*[—–]\s+|[,:;]\s*[—–]\s+|\s+[—–]\s+|"
    r"(?<=[А-Яа-яЁёA-Za-z0-9.,!?…;:])[—–](?=[А-Яа-яЁёA-Za-z0-9])|"
    r"[!?]+\s+|\.{3}\s+|…\s+|\.\s+|[;:]\s+|,\s+)"
)


@dataclass(frozen=True)
class ProsodySegment:
    """Один речевой сегмент абзаца с типом интонации, ролью речи, паузами и числом слов."""

    text: str
    intonation: IntonationType
    pause_before_ms: int
    pause_after_ms: int
    word_count: int
    role: SpeechRole = "narration"
    wh_pos_norm: float = 0.16
    is_standalone: bool = False


def _clean_words_with_spans(text: str) -> list[tuple[str, int]]:
    """Извлекает русские слова и их символьные позиции в тексте (без '+' ударений и дефисов)."""
    cleaned = text.replace("+", "")
    return [(m.group(0).lower(), m.start()) for m in _FIRST_WORD_RE.finditer(cleaned)]


def _count_words(text: str) -> int:
    """Подсчитывает количество русских слов в сегменте."""
    return len(_FIRST_WORD_RE.findall(text.replace("+", "")))


def _count_letters(text: str) -> int:
    """Подсчитывает количество букв в строке (для защиты инициалов и коротких союзов)."""
    return sum(1 for ch in text if ch.isalpha())


def _is_true_wh_word(word_raw: str) -> bool:
    """Проверяет, является ли слово настоящим вопросительным словом (исключая «что-то»/«чтото»/«что-нибудь»)."""
    w = word_raw.lower()
    if "-" in w:
        parts = w.split("-")
        if len(parts) >= 2 and parts[-1] in ("то", "нибудь", "либо", "таки", "ка", "де"):
            return False
        w = parts[0]
    if w in _INDEFINITE_WH_WORDS:
        return False
    return w in _WH_WORDS


def detect_wh_word_pos(text: str) -> float | None:
    """Ищет вопросительное слово в первых 5 словах фразы и возвращает нормированную позицию [0.10..0.55]."""
    words = _clean_words_with_spans(text)
    if not words:
        return None
    text_len = max(1, len(text.replace("+", "")))
    for w, pos in words[:5]:
        if _is_true_wh_word(w):
            norm = pos / float(text_len)
            return round(max(0.10, min(0.55, norm)), 3)
    return None


def classify_sentence_intonation(text: str, end_punct: str) -> tuple[IntonationType, float]:
    """Определяет интонационный тип реплики (ИК-2 vs ИК-3) и позицию фокуса вопросительного слова."""
    ep = end_punct.strip()
    if ("!" in ep and "?" in ep) or text.endswith("?!") or text.endswith("!?"):
        return "excl_quest", 0.16
    if "!" in ep or text.endswith("!"):
        return "excl", 0.16
    if "?" in ep or text.endswith("?"):
        wh_pos = detect_wh_word_pos(text)
        if wh_pos is not None:
            return "quest_wh", wh_pos
        return "quest_yesno", 0.16
    if "…" in ep or "..." in ep or text.endswith("…") or text.endswith("..."):
        return "ellipsis", 0.16
    return "plain", 0.16


def has_expressive_marks(text: str) -> bool:
    """Возвращает True, если в абзаце встречаются знаки интонационного акцента (!, ?, …)."""
    return bool(_HAS_INTONATION_MARK_RE.search(text))


def split_paragraph_for_prosody(
    text: str,
    *,
    period_pause_ms: int = 460,
    comma_pause_ms: int = 200,
    dash_pause_ms: int = 320,
    exclamation_pause_ms: int = 480,
    semicolon_pause_ms: int = 280,
    excl_amount: int = 65,
    split_on_commas: bool = False,
) -> list[ProsodySegment]:
    """Разбивает абзац на просодические сегменты с ролями речи (narration/speech/remark) и точными паузами."""
    raw_stripped = text.strip()
    starts_with_dialogue_dash = bool(_LEADING_DIALOGUE_DASH_RE.match(raw_stripped))
    cleaned = _LEADING_DIALOGUE_DASH_RE.sub("", raw_stripped)
    if not cleaned:
        return []

    segments: list[ProsodySegment] = []
    pending_parts: list[str] = []
    cursor = 0
    current_role: SpeechRole = "speech" if starts_with_dialogue_dash else "narration"

    for m in _PAUSE_SPLIT_RE.finditer(cleaned):
        part = cleaned[cursor : m.start()].strip()
        sep = m.group(1)
        cursor = m.end()

        if part:
            pending_parts.append(part)
        if not pending_parts:
            continue

        pending_str = " ".join(pending_parts).strip()
        sep_trim = sep.strip()
        has_dash = ("—" in sep_trim or "–" in sep_trim)
        next_role: SpeechRole = current_role

        # Диалоговое и внутрифразовое тире.
        if has_dash:
            has_punct_before_dash = bool(sep_trim) and sep_trim[0] in ",.!?…:;"
            if "?!" in sep_trim or "!?" in sep_trim:
                end_punct = "?!"
            elif sep_trim.startswith("!"):
                end_punct = "!"
            elif sep_trim.startswith("?"):
                end_punct = "?"
            elif sep_trim.startswith("…") or sep_trim.startswith("..."):
                end_punct = "…"
            elif sep_trim.startswith("."):
                end_punct = "."
            elif sep_trim.startswith(":") or sep_trim.startswith(";"):
                end_punct = ":"
            else:
                end_punct = ","

            # Автомат переключения ролей срабатывает только на диалоговых границах
            # (когда перед тире стоит знак препинания: , — / . — / ! — / ? — / … — / : —).
            # Внутрифразовое тире («Это — настоящие монстры!») роль не переключает.
            if not has_punct_before_dash:
                pause_after = dash_pause_ms
            elif current_role == "speech":
                next_role = "remark"
                if end_punct in ("?", "!", "?!"):
                    pause_after = max(150, min(250, int(round(dash_pause_ms * 0.60))))
                else:
                    pause_after = max(120, min(220, int(round(dash_pause_ms * 0.52))))
            elif current_role == "remark":
                next_role = "speech"
                if end_punct in (".", ":", "…"):
                    pause_after = max(240, min(400, int(round(dash_pause_ms * 0.92))))
                else:
                    pause_after = max(140, min(230, int(round(dash_pause_ms * 0.55))))
            else:
                if end_punct == ":":
                    next_role = "speech"
                    pause_after = max(240, min(400, int(round(dash_pause_ms * 0.92))))
                else:
                    pause_after = dash_pause_ms
        elif "!" in sep_trim and "?" in sep_trim:
            end_punct = "?!"
            pause_after = exclamation_pause_ms
        elif "!" in sep_trim:
            end_punct = "!"
            pause_after = exclamation_pause_ms
        elif "?" in sep_trim:
            end_punct = "?"
            pause_after = exclamation_pause_ms
        elif sep_trim.startswith(";") or sep_trim.startswith(":"):
            end_punct = ";"
            pause_after = semicolon_pause_ms
        elif sep_trim.startswith(","):
            # По умолчанию не разрываем предложения по запятым (до 180 символов),
            # чтобы Silero v5 / ONNX VITS сохраняли естественный фразовый контур F0.
            if not split_on_commas and len(pending_str) < 180:
                pending_parts[-1] = pending_parts[-1] + ","
                continue
            if _count_letters(pending_str) < 3 and comma_pause_ms <= 120:
                pending_parts[-1] = pending_parts[-1] + ","
                continue
            end_punct = ","
            pause_after = comma_pause_ms
        else:
            is_ellipsis = "…" in sep_trim or "..." in sep_trim
            if not is_ellipsis and _count_letters(part) <= 1:
                # Однобуквенные инициалы («А. С. Пушкин») не разрываем паузой.
                pending_parts[-1] = pending_parts[-1] + "."
                continue
            end_punct = "…" if is_ellipsis else "."
            pause_after = max(period_pause_ms + 80, 480) if is_ellipsis else period_pause_ms
            # После точки авторской ремарки без тире далее идёт обычное повествование.
            if current_role == "remark":
                next_role = "narration"

        pending_parts.clear()
        seg_text = pending_str
        if not seg_text:
            current_role = next_role
            continue
        inton, wh_pos = classify_sentence_intonation(seg_text, end_punct)
        # Для Silero v5 «?!» передаём как «?» (сохраняя вопросительный контур модели) + усилим через DSP.
        silero_punct = "?" if end_punct in ("?!", "!?") else end_punct
        if not seg_text.endswith(silero_punct):
            seg_text = seg_text + silero_punct

        # Короткая микропауза «вдоха» перед восклицательной репликой в середине абзаца.
        pause_before = 45 if (segments and inton in ("excl", "excl_quest") and excl_amount >= 25) else 0
        segments.append(
            ProsodySegment(
                text=seg_text,
                intonation=inton,
                pause_before_ms=pause_before,
                pause_after_ms=max(0, int(pause_after)),
                word_count=max(1, _count_words(seg_text)),
                role=current_role,
                wh_pos_norm=wh_pos,
                is_standalone=False,
            )
        )
        current_role = next_role

    tail = cleaned[cursor:].strip()
    if tail:
        pending_parts.append(tail)
    if pending_parts:
        last_text = " ".join(pending_parts).strip()
        if last_text:
            if last_text.endswith("?!") or last_text.endswith("!?"):
                end_p = "?!"
                silero_text = last_text[:-2] + "?"
            elif last_text.endswith("!"):
                end_p = "!"
                silero_text = last_text
            elif last_text.endswith("?"):
                end_p = "?"
                silero_text = last_text
            elif last_text.endswith("…") or last_text.endswith("..."):
                end_p = "…"
                silero_text = last_text
            else:
                end_p = "."
                silero_text = last_text if last_text[-1] in ".!?…,;:" else (last_text + ".")

            inton, wh_pos = classify_sentence_intonation(last_text, end_p)
            pause_before = 45 if (segments and inton in ("excl", "excl_quest") and excl_amount >= 25) else 0
            segments.append(
                ProsodySegment(
                    text=silero_text,
                    intonation=inton,
                    pause_before_ms=pause_before,
                    pause_after_ms=0,
                    word_count=max(1, _count_words(last_text)),
                    role=current_role,
                    wh_pos_norm=wh_pos,
                    is_standalone=False,
                )
            )

    # Помечаем короткие самостоятельные повествовательные абзацы (<= 4 слов, например «Ей было страшно.»).
    if len(segments) == 1:
        s0 = segments[0]
        if s0.role == "narration" and s0.intonation == "plain" and s0.word_count <= 4:
            segments[0] = ProsodySegment(
                text=s0.text,
                intonation=s0.intonation,
                pause_before_ms=s0.pause_before_ms,
                pause_after_ms=s0.pause_after_ms,
                word_count=s0.word_count,
                role=s0.role,
                wh_pos_norm=s0.wh_pos_norm,
                is_standalone=True,
            )

    return segments


def _eval_piecewise(norm_pos: float, knots: list[tuple[float, float]]) -> float:
    """Кусочно-линейная интерполяция значения контура по нормированному времени [0..1]."""
    if norm_pos <= knots[0][0]:
        return knots[0][1]
    if norm_pos >= knots[-1][0]:
        return knots[-1][1]
    for i in range(len(knots) - 1):
        x0, y0 = knots[i]
        x1, y1 = knots[i + 1]
        if x0 <= norm_pos <= x1:
            t = (norm_pos - x0) / max(1e-6, x1 - x0)
            # Плавное косинусное сглаживание переходов между точками контура.
            smooth_t = 0.5 - 0.5 * math.cos(math.pi * t)
            return y0 + (y1 - y0) * smooth_t
    return knots[-1][1]


def apply_wsola_pitch_contour(
    audio: np.ndarray,
    sr: int,
    pitch_knots: list[tuple[float, float]],
    tempo_knots: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Применяет плавный контур высоты тона (полутона) и темпа методом WSOLA во временной области.

    Окно Ханна 24 мс с 50% перекрытием и фазовым выравниванием по взаимной корреляции
    (диапазон поиска ±6 мс) обеспечивает чистое речевое звучание без металлического звона.
    """
    n = audio.size
    win_len = max(256, int(round(sr * 0.024)))
    if win_len % 2 == 1:
        win_len += 1
    hop = win_len // 2
    if n < win_len * 2:
        return audio

    max_abs_pitch = max(abs(y) for _, y in pitch_knots) if pitch_knots else 0.0
    max_tempo_dev = max(abs(y - 1.0) for _, y in tempo_knots) if tempo_knots else 0.0
    if max_abs_pitch < 0.05 and max_tempo_dev < 0.015:
        return audio

    src = audio.astype(np.float32, copy=False)
    # Периодическое окно Ханна: сумма с 50% перекрытием равна ровно 1.0.
    hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len, dtype=np.float32) / float(win_len))).astype(np.float32)
    search_rad = max(32, int(round(sr * 0.006)))  # ±6 мс покрывает период F0 от 85 Гц
    corr_stride = 4  # Прореживание x4 для ускорения корреляции без потери точности фазы

    # Предварительно оцениваем выходную длину (с запасом под замедление хвоста).
    out_cap = int(n * 1.35) + win_len * 4
    out = np.zeros(out_cap, dtype=np.float32)
    norm_buf = np.zeros(out_cap, dtype=np.float32)

    in_pos = 0.0
    out_pos = 0
    grain_idx = np.arange(win_len, dtype=np.float64)

    while in_pos < n - 1 and out_pos + win_len < out_cap:
        u = min(1.0, max(0.0, in_pos / float(max(1, n - 1))))
        semitones = _eval_piecewise(u, pitch_knots) if pitch_knots else 0.0
        tempo = _eval_piecewise(u, tempo_knots) if tempo_knots else 1.0
        pitch_ratio = 2.0 ** (max(-4.5, min(4.5, semitones)) / 12.0)

        # Находим наилучшее смещение фазы относительно уже записанного хвоста (WSOLA).
        best_offset = 0
        if out_pos >= hop:
            ref = out[out_pos : out_pos + hop : corr_stride]
            ref_norm = float(np.dot(ref, ref))
            if ref_norm > 1e-7:
                # Векторизованный перебор кандидатов смещения с шагом 4 сэмпла (быстрый NumPy).
                cand_step = 4
                lo = max(0, int(in_pos) - search_rad)
                hi = min(n - int(math.ceil(hop * pitch_ratio)) - 2, int(in_pos) + search_rad)
                if hi >= lo:
                    cands = np.arange(lo, hi + 1, cand_step, dtype=np.float64)
                    rel_grid = np.arange(ref.size, dtype=np.float64) * (corr_stride * pitch_ratio)
                    idx_f = cands[:, None] + rel_grid[None, :]
                    idx_i = idx_f.astype(np.int32)
                    frac = (idx_f - idx_i).astype(np.float32)
                    segs = src[idx_i] * (1.0 - frac) + src[idx_i + 1] * frac
                    scores = segs @ ref
                    best_idx = int(np.argmax(scores))
                    best_offset = int(cands[best_idx]) - int(in_pos)

        # Ресемплируем одно окно длиной win_len со скоростью pitch_ratio.
        base_in = max(0.0, in_pos + best_offset)
        sample_pos = base_in + grain_idx * pitch_ratio
        sample_pos = np.clip(sample_pos, 0.0, float(n - 2))
        idx0 = sample_pos.astype(np.int32)
        frac = (sample_pos - idx0).astype(np.float32)
        grain = src[idx0] * (1.0 - frac) + src[idx0 + 1] * frac

        out[out_pos : out_pos + win_len] += grain * hann
        norm_buf[out_pos : out_pos + win_len] += hann

        # Шаг чтения определяет итоговый темп: tempo > 1.0 ускоряет, tempo < 1.0 замедляет.
        in_pos += hop * max(0.75, min(1.30, tempo))
        out_pos += hop

    final_len = min(out_cap, out_pos + hop)
    res = out[:final_len]
    den = norm_buf[:final_len]
    mask = den > 1e-3
    res[mask] /= den[mask]
    # Лёгкий 3 мс фейд краёв устраняет возможные микрощелчки на границе WSOLA-окна.
    fade = min(max(16, int(round(sr * 0.003))), final_len // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        res[:fade] *= ramp
        res[-fade:] *= ramp[::-1]
    return res.astype(np.float32, copy=False)


def _apply_presence_boost(audio: np.ndarray, sr: int, gain_db: float) -> np.ndarray:
    """Мягко добавляет яркость или ослабляет присутствие на 2.8 кГц (прямая речь vs ремарка)."""
    if sosfilt is None or abs(gain_db) < 0.1 or audio.size == 0:
        return audio
    sos = _biquad_peaking(2800.0, float(gain_db), sr, q=1.0)
    return sosfilt(sos, audio.astype(np.float64)).astype(np.float32)


def _apply_warmth_boost(audio: np.ndarray, sr: int, gain_db: float) -> np.ndarray:
    """Добавляет грудную теплоту (180 Гц low-shelf) для весомых восклицаний и драматизма."""
    if sosfilt is None or abs(gain_db) < 0.1 or audio.size == 0:
        return audio
    sos = _biquad_lowshelf(180.0, float(gain_db), sr, slope=0.85)
    return sosfilt(sos, audio.astype(np.float64)).astype(np.float32)


def _apply_gain_envelope(audio: np.ndarray, gain_db_knots: list[tuple[float, float]]) -> np.ndarray:
    """Применяет плавную огибающую громкости в децибелах вдоль сегмента с мягким лимитером."""
    n = audio.size
    if n == 0:
        return audio
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    xs = np.array([k[0] for k in gain_db_knots], dtype=np.float64)
    ys = np.array([k[1] for k in gain_db_knots], dtype=np.float64)
    db_curve = np.interp(u, xs, ys)
    lin_gain = (10.0 ** (db_curve / 20.0)).astype(np.float32)
    boosted = audio * lin_gain
    # Мягкое ограничение, чтобы усиление восклицаний никогда не давало цифрового клиппинга.
    peak = float(np.max(np.abs(boosted)))
    if peak > 0.94:
        boosted = np.tanh(boosted * 1.15) / math.tanh(1.15)
    return boosted.astype(np.float32, copy=False)


def _resample_knots(knots: list[tuple[float, float]], grid: tuple[float, ...]) -> list[float]:
    """Сэмплирует кусочный контур на общую временную сетку для сложения ролевого и интонационного слоёв."""
    return [_eval_piecewise(x, knots) for x in grid]


def apply_segment_intonation(
    audio: np.ndarray,
    sr: int,
    intonation: IntonationType,
    *,
    excl_amount: int = 65,
    quest_amount: int = 65,
    word_count: int = 4,
    reserve_headroom: bool = True,
    narrative_contour_st: list[float] | tuple[float, ...] | None = None,
    role: SpeechRole = "narration",
    wh_pos_norm: float = 0.16,
    is_standalone: bool = False,
) -> np.ndarray:
    """Накладывает ролевой и просодический контур на сегмент за ОДИН чистый проход WSOLA.

    Объединяет два слоя без повторного ресемплинга:
    1) Ролевой слой: прямая речь (+0.55 st, ярче), авторская ремарка (-1.10..-1.45 st, -2.0 дБ),
       короткая драматическая фраза («Ей было страшно.», ниже и медленнее) или повествовательная каденция ИК-1.
    2) Интонационный слой поверх нативной просодии Silero: ИК-3 (общий вопрос с посттоническим спадом),
       ИК-2 (специальный вопрос с фокусом на wh_pos_norm и нисходящим хвостом), весомое восклицание
       с грудной теплотой, «?!» и многоточие «…».
    """
    if audio.size < 256:
        return audio

    e_lvl = max(0.0, min(1.0, float(excl_amount) / 100.0))
    q_lvl = max(0.0, min(1.0, float(quest_amount) / 100.0))
    expr_lvl = max(e_lvl, q_lvl)
    ell_lvl = expr_lvl

    # Базовый headroom для обычных сегментов, чтобы восклицания заметно выделялись после нормализации.
    base_db = -2.2 * e_lvl if (reserve_headroom and e_lvl > 0.05) else 0.0

    # Если все уровни выразительности нулевые и нет ручного контура — быстрый возврат без WSOLA.
    has_manual_contour = bool(
        narrative_contour_st
        and len(narrative_contour_st) == 5
        and max(abs(float(v)) for v in narrative_contour_st) >= 0.08
    )
    if expr_lvl < 0.02 and not has_manual_contour:
        return audio

    # 1. Ролевой слой: базовый сдвиг высоты, темпа, яркости и громкости.
    role_pitch_knots: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 0.0)]
    role_tempo_knots: list[tuple[float, float]] = [(0.0, 1.0), (1.0, 1.0)]
    role_db = 0.0
    presence_db = 0.0
    warmth_db = 0.0

    if role == "speech":
        # Живая реплика персонажа: чуть выше и ярче автора, но без «отрыва» от базового тембра.
        role_pitch_knots = [(0.0, 0.70 * expr_lvl), (0.35, 0.80 * expr_lvl), (1.0, 0.55 * expr_lvl)]
        role_db = 0.8 * expr_lvl
        presence_db += 1.1 * expr_lvl
    elif role == "remark":
        # Авторская ремарка после/внутри реплики: уверенный спад тона и громкости (-2.8 дБ), мягкий тон.
        role_pitch_knots = [
            (0.00, -1.25 * expr_lvl),
            (0.65, -1.45 * expr_lvl),
            (1.00, -1.70 * expr_lvl),
        ]
        role_db = (-3.0 if word_count <= 4 else -2.6) * expr_lvl
        presence_db -= 1.6 * expr_lvl
        if word_count <= 4 and expr_lvl >= 0.05:
            t_fast = 1.0 + 0.04 * expr_lvl
            role_tempo_knots = [(0.0, t_fast), (1.0, t_fast)]
    elif intonation == "plain":
        if is_standalone:
            # Короткая самостоятельная драматическая фраза («Ей было страшно.»): ниже, тише, весомо медленнее.
            role_pitch_knots = [
                (0.00, -0.75 * expr_lvl),
                (0.60, -1.00 * expr_lvl),
                (1.00, -1.25 * expr_lvl),
            ]
            t_slow = 1.0 - 0.13 * expr_lvl
            t_tail = 1.0 - 0.16 * expr_lvl
            role_tempo_knots = [(0.0, t_slow), (0.65, t_slow), (1.0, t_tail)]
            role_db = -1.6 * expr_lvl
        elif has_manual_contour and word_count >= 3 and narrative_contour_st is not None:
            xs = (0.00, 0.25, 0.50, 0.75, 1.00)
            role_pitch_knots = [(xs[i], max(-1.8, min(1.8, float(narrative_contour_st[i])))) for i in range(5)]
        elif word_count >= 5 and expr_lvl >= 0.05:
            # Мягкая русская повествовательная каденция ИК-1 + деликатное предпаузальное замедление хвоста.
            role_pitch_knots = [
                (0.00, 0.20 * expr_lvl),
                (0.20, 0.35 * expr_lvl),
                (0.55, 0.00),
                (0.85, -0.50 * expr_lvl),
                (1.00, -0.75 * expr_lvl),
            ]
            role_tempo_knots = [
                (0.00, 1.0),
                (0.80, 1.0),
                (1.00, 1.0 - 0.08 * expr_lvl),
            ]

    # 2. Интонационный слой (складывается с ролевым слоем на общей временной сетке для единого WSOLA).
    inton_pitch_knots: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 0.0)]
    inton_tempo_knots: list[tuple[float, float]] = [(0.0, 1.0), (1.0, 1.0)]
    gain_knots: list[tuple[float, float]] = [(0.0, base_db + role_db), (1.0, base_db + role_db)]

    if intonation == "excl" and e_lvl >= 0.02:
        # Весомое драматическое восклицание («Это настоящие монстры!»):
        # ощутимая опора на ключевое слово (0.30..0.68), плотный низ + яркость + энергия.
        inton_pitch_knots = [
            (0.00, 0.40 * e_lvl),
            (0.28, 1.65 * e_lvl),
            (0.62, 1.25 * e_lvl),
            (0.86, 0.30 * e_lvl),
            (1.00, -0.10 * e_lvl),
        ]
        if word_count >= 2:
            inton_tempo_knots = [
                (0.00, 1.0 - 0.09 * e_lvl),
                (0.68, 1.0 - 0.07 * e_lvl),
                (1.00, 1.0 - 0.09 * e_lvl),
            ]
        warmth_db += 1.8 * e_lvl
        presence_db += 2.1 * e_lvl
        gain_knots = [
            (0.00, base_db + role_db + 2.5 * e_lvl),
            (0.35, base_db + role_db + 3.0 * e_lvl),
            (0.80, base_db + role_db + 2.3 * e_lvl),
            (1.00, base_db + role_db + 1.2 * e_lvl),
        ]
    elif intonation == "quest_yesno" and q_lvl >= 0.02:
        if word_count <= 2:
            # Короткий общий вопрос («На Вайпере?»): пик на ударной основе (0.58..0.76) без писка хвоста.
            inton_pitch_knots = [
                (0.00, 0.10 * q_lvl),
                (0.35, 0.55 * q_lvl),
                (0.62, 1.55 * q_lvl),
                (0.78, 1.30 * q_lvl),
                (1.00, 0.65 * q_lvl),
            ]
        else:
            # Многословный общий вопрос ИК-3 («Вы бы поверили?» / «А у меня разве...»):
            # Silero уже делает собственный пик ИК-3; мягко подчёркиваем фокус на 0.55..0.74 и держим чистый спад.
            inton_pitch_knots = [
                (0.00, 0.00),
                (0.35, 0.25 * q_lvl),
                (0.58, 1.15 * q_lvl),
                (0.74, 1.05 * q_lvl),
                (1.00, 0.10 * q_lvl),
            ]
        inton_tempo_knots = [(0.00, 1.0), (0.65, 1.0), (1.00, 1.0 - 0.05 * q_lvl)]
        presence_db += 0.9 * q_lvl
        gain_knots = [
            (0.00, base_db + role_db),
            (0.52, base_db + role_db + 0.5 * q_lvl),
            (0.76, base_db + role_db + 1.1 * q_lvl),
            (1.00, base_db + role_db + 0.3 * q_lvl),
        ]
    elif intonation == "quest_wh" and q_lvl >= 0.02:
        # ИК-2: фокусный пик точно на вопросительном слове (wh_pos_norm) + естественный нисходящий хвост.
        p = max(0.10, min(0.55, float(wh_pos_norm)))
        p_pre = max(0.02, p - 0.10)
        p_post = min(0.78, p + 0.18)
        inton_pitch_knots = [
            (0.00, 0.35 * q_lvl),
            (p_pre, 0.70 * q_lvl),
            (p, 1.25 * q_lvl),
            (p_post, 0.40 * q_lvl),
            (0.84, -0.20 * q_lvl),
            (1.00, -0.45 * q_lvl),
        ]
        presence_db += 0.8 * q_lvl
        gain_knots = [
            (0.00, base_db + role_db + 0.8 * q_lvl),
            (p, base_db + role_db + 1.4 * q_lvl),
            (p_post, base_db + role_db + 0.3 * q_lvl),
            (1.00, base_db + role_db - 0.2 * q_lvl),
        ]
    elif intonation == "excl_quest" and expr_lvl >= 0.02:
        lvl = expr_lvl
        inton_pitch_knots = [
            (0.00, 0.50 * lvl),
            (0.28, 1.25 * lvl),
            (0.66, 1.75 * lvl),
            (0.82, 1.45 * lvl),
            (1.00, 0.75 * lvl),
        ]
        inton_tempo_knots = [(0.00, 1.0 - 0.06 * lvl), (1.00, 1.0 - 0.06 * lvl)]
        warmth_db += 1.4 * lvl
        presence_db += 2.0 * lvl
        gain_knots = [
            (0.00, base_db + role_db + 1.8 * lvl),
            (0.45, base_db + role_db + 2.6 * lvl),
            (0.85, base_db + role_db + 2.2 * lvl),
            (1.00, base_db + role_db + 1.2 * lvl),
        ]
    elif intonation == "ellipsis" and ell_lvl >= 0.02:
        # Многоточие «…»: весомое задумчивое растяжение всей фразы и мягкое затухание хвоста.
        inton_pitch_knots = [
            (0.00, 0.00),
            (0.42, 0.35 * ell_lvl),
            (0.72, -0.15 * ell_lvl),
            (1.00, -0.55 * ell_lvl),
        ]
        tempo_base = 1.0 - 0.08 * ell_lvl if word_count <= 3 else 1.0
        inton_tempo_knots = [
            (0.00, tempo_base),
            (0.55, tempo_base),
            (0.82, 1.0 - 0.14 * ell_lvl),
            (1.00, 1.0 - 0.20 * ell_lvl),
        ]
        gain_knots = [
            (0.00, base_db + role_db),
            (0.62, base_db + role_db),
            (0.84, base_db + role_db - 1.5 * ell_lvl),
            (1.00, base_db + role_db - 2.8 * ell_lvl),
        ]

    # Сводим два контура в единый безопасный профиль WSOLA (ограничение ±2.2 st исключает искажение формант).
    grid_set = {0.0, 1.0}
    for k_list in (role_pitch_knots, inton_pitch_knots, role_tempo_knots, inton_tempo_knots):
        for x, _ in k_list:
            grid_set.add(round(max(0.0, min(1.0, float(x))), 4))
    grid = tuple(sorted(grid_set))

    rp = _resample_knots(role_pitch_knots, grid)
    ip = _resample_knots(inton_pitch_knots, grid)
    rt = _resample_knots(role_tempo_knots, grid)
    it = _resample_knots(inton_tempo_knots, grid)

    combined_pitch = [(grid[i], max(-2.2, min(2.2, rp[i] + ip[i]))) for i in range(len(grid))]
    combined_tempo = [(grid[i], max(0.75, min(1.22, rt[i] * it[i]))) for i in range(len(grid))]

    out = apply_wsola_pitch_contour(audio, sr, combined_pitch, combined_tempo)
    if abs(warmth_db) >= 0.1:
        out = _apply_warmth_boost(out, sr, warmth_db)
    if abs(presence_db) >= 0.1:
        out = _apply_presence_boost(out, sr, presence_db)
    if any(abs(y) >= 0.05 for _, y in gain_knots):
        out = _apply_gain_envelope(out, gain_knots)
    return out


def adjust_pauses_for_block(
    block_type: str,
    *,
    period_pause_ms: int,
    comma_pause_ms: int,
    dash_pause_ms: int,
    exclamation_pause_ms: int,
    semicolon_pause_ms: int,
) -> tuple[int, int, int, int, int]:
    """Корректирует внутристрочные паузы знаков препинания под тип блока (например, для стихов).

    Внутри поэтической строки запятые и короткие тире звучат естественнее с лёгким сжатием
    паузы, чтобы не рвать стихотворный размер, тогда как в эпиграфах и цитатах темп
    пауз остаётся чуть более размеренным.
    """
    bt = (block_type or "prose").strip().lower()
    if bt == "poem":
        return (
            max(120, int(round(period_pause_ms * 0.85))),
            max(80, int(round(comma_pause_ms * 0.72))),
            max(140, int(round(dash_pause_ms * 0.80))),
            max(160, int(round(exclamation_pause_ms * 0.85))),
            max(110, int(round(semicolon_pause_ms * 0.80))),
        )
    if bt in ("epigraph", "cite"):
        return (
            min(1500, int(round(period_pause_ms * 1.12))),
            min(1500, int(round(comma_pause_ms * 1.08))),
            min(1500, int(round(dash_pause_ms * 1.08))),
            min(1500, int(round(exclamation_pause_ms * 1.05))),
            min(1500, int(round(semicolon_pause_ms * 1.10))),
        )
    return (
        period_pause_ms,
        comma_pause_ms,
        dash_pause_ms,
        exclamation_pause_ms,
        semicolon_pause_ms,
    )


def apply_poetic_pacing(audio: np.ndarray, sr: int, stanza_end: bool = False) -> np.ndarray:
    """Применяет мягкий стихотворный ритм к озвученной строке <poem> методом WSOLA.

    Замедляет строку на ~7% без изменения высоты тона, а на последней строке строфы
    (stanza_end=True) дополнительно делает деликатное замедление и мягкий спад тона в конце.
    """
    if audio.size < 512:
        return audio
    if stanza_end:
        pitch_knots = [(0.00, 0.0), (0.72, 0.0), (1.00, -0.35)]
        tempo_knots = [(0.00, 0.93), (0.70, 0.92), (1.00, 0.86)]
    else:
        pitch_knots = [(0.00, 0.0), (0.80, 0.0), (1.00, 0.15)]
        tempo_knots = [(0.00, 0.93), (1.00, 0.93)]
    return apply_wsola_pitch_contour(audio, sr, pitch_knots, tempo_knots)


def compute_inter_paragraph_pause_ms(
    *,
    block_type: str = "prose",
    stanza_end: bool = False,
    group_id: str | None = None,
    next_block_type: str | None = None,
    next_group_id: str | None = None,
    base_pause_ms: int = 380,
) -> int:
    """Вычисляет художественную паузу после абзаца/строки с учётом семантического типа блока.

    Алгоритм синхронизирован между Windows (Python), Angular UI и Android (Java):
    - внутри одной строфы стиха пауза короткая (~45% базовой, 120..210 мс), сохраняет ритм;
    - на границе строф (stanza_end=True) пауза увеличивается (~+160 мс, от 480 мс);
    - после заголовка, эпиграфа или окончания всего стиха/цитаты — отчётливая пауза (~1.45x).
    """
    base = max(0, int(base_pause_ms))
    bt = (block_type or "prose").strip().lower()
    nbt = (next_block_type or "prose").strip().lower()
    same_group = bool(group_id and next_group_id and group_id == next_group_id)

    if bt == "title":
        return max(int(round(base * 1.45)), 560)
    if bt == "poem":
        if same_group and nbt == "poem" and not stanza_end:
            return max(120, min(210, int(round(base * 0.45))))
        if same_group and stanza_end:
            return max(base + 160, 480)
        return max(int(round(base * 1.50)), 580)
    if bt in ("epigraph", "cite"):
        if same_group and nbt == bt:
            return max(180, int(round(base * 0.78)))
        return max(int(round(base * 1.50)), 580)
    return base
