"""Офлайн-движок синтеза речи Silero TTS v5 (v5_cis_base.pt, MIT) для читалки reederFB.

Поддерживает мгновенную генерацию абзацев на RTX 4070 CUDA (или CPU),
SSML-регулировку темпа и высоты, а также LRU-кэш последних озвученных фрагментов
для бесшовного переключения и перемотки книги.
"""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Tuple

import numpy as np

from .config import CUDA_LOCK, SILERO_MODEL_PATH
from .intonation import (
    apply_segment_intonation,
    has_expressive_marks,
    split_paragraph_for_prosody,
)
from .silero_voice_tuning import apply_silero_voice_cleanup


# Регулярные выражения для расстановки естественных дикторских пауз SSML на «!», «—», «,», «;», «:».
_LEADING_DASH_RE = re.compile(r"^\s*[—–]\s+")
_PUNCT_DASH_RE = re.compile(r"([.!?…]+)\s*[—–]\s+")
_COMMA_DASH_RE = re.compile(r",\s*[—–]\s+")
_INLINE_DASH_RE = re.compile(r"\s*[—–]\s+")
_EXCL_CLAUSE_RE = re.compile(r"([^.!?;:<>]+?!+)")
_EXCL_PAUSE_RE = re.compile(r"([!?]+)(?!<break|</prosody>)\s+(?=\S)")
_EXCL_AFTER_PROSODY_RE = re.compile(r"(</prosody>)(?!<break)\s+(?=\S)")
_PERIOD_PAUSE_RE = re.compile(r"(?<!\b[А-Яа-яЁё])(\.{3}|…|\.)(?!<break)\s+(?=\S)")
_COMMA_PAUSE_RE = re.compile(r",(?!<break)\s+")
_SEMI_COLON_PAUSE_RE = re.compile(r"([;:])(?!<break)\s+")
_HAS_PAUSE_PUNCT_RE = re.compile(r"[,;:—–!?.…]")
_HAS_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_HAS_LATIN_RE = re.compile(r"[A-Za-z]")

logger = logging.getLogger("reederfb.tts.silero")

# Фонетическая таблица для редких не-русских фрагментов без единой кириллической буквы («Stalker.», «OK»).
_LATIN_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("shch", "щ"),
    ("sch", "щ"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ph", "ф"),
    ("th", "т"),
    ("ck", "к"),
    ("qu", "кв"),
    ("yo", "ё"),
    ("yu", "ю"),
    ("ya", "я"),
    ("ts", "ц"),
    ("ee", "и"),
    ("oo", "у"),
)
_LATIN_CHARS_MAP: dict[str, str] = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "и", "z": "з",
}


def _transliterate_latin_to_ru(text: str) -> str:
    """Транслитерирует латинские слова в кириллицу как безопасный фолбэк для Silero v5."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        low = ch.lower()
        if "a" <= low <= "z":
            matched = False
            tail_low = text[i : i + 4].lower()
            for dig, repl in _LATIN_DIGRAPHS:
                if tail_low.startswith(dig):
                    out.append(repl.upper() if ch.isupper() and len(repl) == 1 else (repl.capitalize() if ch.isupper() else repl))
                    i += len(dig)
                    matched = True
                    break
            if matched:
                continue
            repl = _LATIN_CHARS_MAP.get(low, "")
            if repl:
                out.append(repl.upper() if ch.isupper() and len(repl) == 1 else (repl.capitalize() if ch.isupper() else repl))
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _ensure_silero_speakable(text: str) -> str:
    """Гарантирует наличие произносимых кириллических символов для модели Silero v5."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if _HAS_CYRILLIC_RE.search(cleaned):
        return cleaned
    if _HAS_LATIN_RE.search(cleaned):
        translit = _transliterate_latin_to_ru(cleaned).strip()
        if _HAS_CYRILLIC_RE.search(translit):
            logger.info("Транслитерация некириллического фрагмента для Silero: %r -> %r", cleaned[:60], translit[:60])
            return translit
    return ""


def _apply_tts_safe(
    model: Any,
    *,
    text: str,
    ssml_text: str | None,
    speaker: str,
    sample_rate: int,
) -> Any | None:
    """Вызывает model.apply_tts с безопасным фолбэком SSML -> plain text и защитой от непроизносимых строк."""
    if ssml_text is not None:
        try:
            return model.apply_tts(
                ssml_text=ssml_text,
                speaker=speaker,
                sample_rate=sample_rate,
            )
        except ValueError as exc:
            # Если SSML-парсер Silero отклонил конкретную комбинацию тегов, пробуем обычный текст.
            logger.warning("Silero отклонил SSML (%r), переход на plain text: %r", str(exc), text)
    try:
        return model.apply_tts(
            text=text,
            speaker=speaker,
            sample_rate=sample_rate,
        )
    except ValueError as exc:
        if not str(exc).strip():
            logger.warning("Silero пропустил непроизносимый сегмент: %r", text)
            return None
        raise


def _build_ssml_with_pauses(
    text: str,
    rate: str = "medium",
    pitch: str = "medium",
    period_pause_ms: int = 280,
    comma_pause_ms: int = 220,
    dash_pause_ms: int = 380,
    exclamation_pause_ms: int = 360,
    semicolon_pause_ms: int = 240,
) -> str:
    """Формирует SSML для Silero v5 с настраиваемыми паузами на «.», «!», «—», «,», «;», «:».

    По умолчанию Silero v5 почти не делает паузу на «!» (~0 мс), «—» (~38 мс) и «,» (~74 мс),
    а также слабо выделяет восклицательную интонацию. Функция:
    - выделяет восклицательные реплики («...!» / «...?!») повышением тона <prosody pitch="high">;
    - вставляет явные паузы <break> согласно пользовательским настройкам в миллисекундах,
      не разрывая однобуквенные инициалы («А. С. Пушкин»).
    """
    p_ms = max(0, min(1500, int(period_pause_ms)))
    c_ms = max(0, min(1500, int(comma_pause_ms)))
    d_ms = max(0, min(1500, int(dash_pause_ms)))
    e_ms = max(0, min(1500, int(exclamation_pause_ms)))
    s_ms = max(0, min(1500, int(semicolon_pause_ms)))
    punct_dash_ms = min(1500, max(d_ms, p_ms) + 40) if d_ms > 0 else 0

    safe = html.escape(text, quote=False)
    # 1. Диалоговое тире в самом начале реплики убираем, чтобы не вставлять паузу перед первым словом.
    safe = _LEADING_DASH_RE.sub("", safe)
    # 2. Базовая высота (выразительная интонация для !, ? и … выполняется точным контурным DSP).
    base_pitch = pitch or "medium"
    # 3. Тире после конечного знака препинания («Привет! — сказал он.»).
    if punct_dash_ms > 0:
        safe = _PUNCT_DASH_RE.sub(rf'\1<break time="{punct_dash_ms}ms"/> ', safe)
    else:
        safe = _PUNCT_DASH_RE.sub(r"\1 ", safe)
    # 4. Пауза после восклицательных/вопросительных предложений перед продолжением абзаца.
    if e_ms > 0:
        safe = _EXCL_PAUSE_RE.sub(rf'\1<break time="{e_ms}ms"/> ', safe)
    # 4б. Пауза после точки и многоточия между предложениями внутри абзаца (без разрыва инициалов).
    if p_ms > 0:
        safe = _PERIOD_PAUSE_RE.sub(rf'\1<break time="{p_ms}ms"/> ', safe)
    # 5. Диалоговая связка «, — » и внутрифразовое тире («Он замер — в комнате было тихо.»).
    if d_ms > 0:
        safe = _COMMA_DASH_RE.sub(f',<break time="{d_ms}ms"/> ', safe)
        safe = _INLINE_DASH_RE.sub(f',<break time="{d_ms}ms"/> ', safe)
    else:
        safe = _COMMA_DASH_RE.sub(", ", safe)
        safe = _INLINE_DASH_RE.sub(" ", safe)
    # 6. Обычная запятая.
    if c_ms > 0:
        safe = _COMMA_PAUSE_RE.sub(f',<break time="{c_ms}ms"/> ', safe)
    # 7. Точка с запятой и двоеточие.
    if s_ms > 0:
        safe = _SEMI_COLON_PAUSE_RE.sub(rf'\1<break time="{s_ms}ms"/> ', safe)
    return (
        f'<speak><prosody rate="{rate or "medium"}" '
        f'pitch="{base_pitch}">{safe}</prosody></speak>'
    )


def _build_segment_ssml(
    text: str,
    rate: str = "medium",
    pitch: str = "medium",
    comma_pause_ms: int = 200,
    semicolon_pause_ms: int = 280,
) -> str | None:
    """Формирует компактный SSML для одного цельного просодического сегмента Silero v5.

    Сохраняет живую фразовую интонацию целого предложения (без разрыва инференса на запятых),
    подставляя точные внутренние паузы <break> на запятых и двоеточиях/точках с запятой,
    а при необходимости — базовый rate/pitch. Не ставит <break> после завершающего знака.
    """
    c_ms = max(0, min(1500, int(comma_pause_ms)))
    s_ms = max(0, min(1500, int(semicolon_pause_ms)))
    need_rate_pitch = bool((rate and rate != "medium") or (pitch and pitch != "medium"))

    safe = html.escape(text, quote=False)
    has_internal_comma = c_ms > 100 and bool(_COMMA_PAUSE_RE.search(safe))
    has_internal_semi = s_ms > 100 and bool(_SEMI_COLON_PAUSE_RE.search(safe))

    if not need_rate_pitch and not has_internal_comma and not has_internal_semi:
        return None

    if has_internal_comma:
        safe = _COMMA_PAUSE_RE.sub(f',<break time="{c_ms}ms"/> ', safe)
    if has_internal_semi:
        # Заменяем только внутренние «; » / «: », перед которыми и после которых есть текст.
        safe = re.sub(rf"([;:])(?!<break)\s+(?=\S)", rf'\1<break time="{s_ms}ms"/> ', safe)

    return (
        f'<speak><prosody rate="{rate or "medium"}" '
        f'pitch="{pitch or "medium"}">{safe}</prosody></speak>'
    )


class SileroBookEngine:
    """Потокобезопасный менеджер локальной модели Silero TTS v5 (MIT)."""

    def __init__(self, cache_capacity: int = 32) -> None:
        self._lock = threading.RLock()
        self._model: Any = None
        self._device_name = "Не инициализирован"
        self._cache: OrderedDict[tuple[Any, ...], Tuple[np.ndarray, int]] = OrderedDict()
        self._cache_capacity = cache_capacity

    def clear_cache(self) -> None:
        """Сбрасывает LRU-кэш синтезированных фраз (например, после смены словаря фамилий)."""
        with self._lock:
            self._cache.clear()

    def unload(self) -> None:
        """Выгружает модель Silero v5 из VRAM, освобождая видеопамять под студийный CosyVoice 3.0."""
        with self._lock:
            if self._model is not None:
                with CUDA_LOCK:
                    self._model = None
                    import gc

                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                logger.info("Модель Silero v5 выгружена из памяти (%s)", self._device_name)

    def _ensure_loaded(self) -> Any:
        """Загружает пакет v5_cis_base.pt из локальной папки models/ на GPU или CPU."""
        if self._model is not None:
            return self._model

        if not SILERO_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Локальный файл модели Silero не найден: {SILERO_MODEL_PATH}"
            )

        import torch

        t0 = time.perf_counter()
        importer = torch.package.PackageImporter(str(SILERO_MODEL_PATH))
        model = importer.load_pickle("tts_models", "model")
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        model.to(device)
        self._model = model
        self._device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
        logger.info("Модель Silero v5 загружена за %.2f с (%s)", time.perf_counter() - t0, self._device_name)
        return self._model

    def get_status(self) -> dict[str, Any]:
        """Возвращает сведения об оборудовании и готовности модели Silero v5."""
        cuda_ok = False
        gpu_name = "CPU"
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = torch.cuda.get_device_name(0)
        except ImportError:
            pass

        return {
            "model_ready": SILERO_MODEL_PATH.is_file(),
            "loaded": self._model is not None,
            "cuda_available": cuda_ok,
            "device": gpu_name,
        }

    @staticmethod
    def _trim_segment_edges(wav: np.ndarray, sr: int) -> np.ndarray:
        """Обрезает избыточную краевую тишину сегмента (оставляя 18 мс запас и 4 мс фейд)."""
        keep = int(sr * 0.018)
        fade = max(16, int(sr * 0.004))
        n = wav.size
        if n <= keep * 2:
            return wav
        non_silent = np.flatnonzero(np.abs(wav) >= 0.006)
        if non_silent.size == 0:
            return wav
        start = max(0, int(non_silent[0]) - keep)
        end = min(n, int(non_silent[-1]) + keep + 1)
        out = wav[start:end].copy()
        f = min(fade, out.size // 4)
        if f > 1:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
            out[:f] *= ramp
            out[-f:] *= ramp[::-1]
        return out

    def synthesize_raw(
        self,
        *,
        text: str,
        speaker: str = "ru_ekaterina",
        silero_rate: str = "medium",
        silero_pitch: str = "medium",
        requested_sr: int = 48000,
        period_pause_ms: int = 280,
        comma_pause_ms: int = 220,
        dash_pause_ms: int = 380,
        exclamation_pause_ms: int = 360,
        semicolon_pause_ms: int = 240,
        intonation_excl_amount: int = 60,
        intonation_quest_amount: int = 60,
        narrative_contour_st: list[float] | tuple[float, ...] | None = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Синтезирует сырой аудиосигнал одного абзаца с кэшированием и контурной интонацией."""
        native_sr = 48000 if requested_sr >= 32000 else (24000 if requested_sr >= 16000 else 8000)
        clean_text = _ensure_silero_speakable(text)
        if not clean_text:
            return np.zeros(0, dtype=np.float32), native_sr, 0.0

        excl_amt = max(0, min(100, int(intonation_excl_amount)))
        quest_amt = max(0, min(100, int(intonation_quest_amount)))
        norm_contour: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
        if narrative_contour_st and len(narrative_contour_st) == 5:
            norm_contour = tuple(round(max(-1.8, min(1.8, float(v))), 2) for v in narrative_contour_st)
        has_narrative_contour = max(abs(v) for v in norm_contour) >= 0.08
        cache_key = (
            clean_text,
            speaker,
            silero_rate,
            silero_pitch,
            native_sr,
            int(period_pause_ms),
            int(comma_pause_ms),
            int(dash_pause_ms),
            int(exclamation_pause_ms),
            int(semicolon_pause_ms),
            excl_amt,
            quest_amt,
            norm_contour,
        )

        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                cached_wav, cached_sr = self._cache[cache_key]
                return cached_wav.copy(), cached_sr, 0.0

            started = time.perf_counter()

            # Порядок захвата блокировок строго единообразен (self._lock -> CUDA_LOCK),
            # чтобы исключить дедлоки и гонку с захватом CUDAGraph в StudioCosyVoiceEngine.
            with CUDA_LOCK:
                model = self._ensure_loaded()

                import torch

                available = getattr(model, "speakers", [])
                chosen_speaker = speaker if speaker in available else "ru_ekaterina"
                use_prosody_segments = (excl_amt > 0 or quest_amt > 0 or has_narrative_contour)

                with torch.inference_mode():
                    if use_prosody_segments:
                        segments = split_paragraph_for_prosody(
                            clean_text,
                            period_pause_ms=period_pause_ms,
                            comma_pause_ms=comma_pause_ms,
                            dash_pause_ms=dash_pause_ms,
                            exclamation_pause_ms=exclamation_pause_ms,
                            semicolon_pause_ms=semicolon_pause_ms,
                            excl_amount=excl_amt,
                            split_on_commas=False,
                        )
                        has_excl = any(s.intonation in ("excl", "excl_quest") for s in segments)
                        parts: list[np.ndarray] = []
                        for idx, seg in enumerate(segments):
                            seg_text = _ensure_silero_speakable(seg.text)
                            if not seg_text:
                                continue
                            ssml_seg = _build_segment_ssml(
                                seg_text,
                                rate=silero_rate or "medium",
                                pitch=silero_pitch or "medium",
                                comma_pause_ms=comma_pause_ms,
                                semicolon_pause_ms=semicolon_pause_ms,
                            )
                            seg_tensor = _apply_tts_safe(
                                model,
                                text=seg_text,
                                ssml_text=ssml_seg,
                                speaker=chosen_speaker,
                                sample_rate=native_sr,
                            )
                            if seg_tensor is None:
                                continue
                            seg_wav = seg_tensor.detach().cpu().numpy().astype(np.float32)
                            if seg_wav.size == 0:
                                continue
                            seg_wav = self._trim_segment_edges(seg_wav, native_sr)
                            seg_wav = apply_segment_intonation(
                                seg_wav,
                                native_sr,
                                seg.intonation,
                                excl_amount=excl_amt,
                                quest_amount=quest_amt,
                                word_count=seg.word_count,
                                reserve_headroom=has_excl,
                                narrative_contour_st=norm_contour if has_narrative_contour else None,
                                role=seg.role,
                                wh_pos_norm=seg.wh_pos_norm,
                                is_standalone=seg.is_standalone,
                            )
                            if seg.pause_before_ms > 0 and parts:
                                parts.append(np.zeros(int(native_sr * seg.pause_before_ms / 1000.0), dtype=np.float32))
                            parts.append(seg_wav)
                            if idx < len(segments) - 1 and seg.pause_after_ms > 0:
                                eff_ms = max(0, seg.pause_after_ms - 36)
                                if eff_ms > 0:
                                    parts.append(np.zeros(int(native_sr * eff_ms / 1000.0), dtype=np.float32))
                        wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
                    else:
                        has_pause_punct = bool(_HAS_PAUSE_PUNCT_RE.search(clean_text))
                        use_ssml = (
                            has_pause_punct
                            or (silero_rate and silero_rate != "medium")
                            or (silero_pitch and silero_pitch != "medium")
                        )
                        ssml = (
                            _build_ssml_with_pauses(
                                clean_text,
                                rate=silero_rate or "medium",
                                pitch=silero_pitch or "medium",
                                period_pause_ms=period_pause_ms,
                                comma_pause_ms=comma_pause_ms,
                                dash_pause_ms=dash_pause_ms,
                                exclamation_pause_ms=exclamation_pause_ms,
                                semicolon_pause_ms=semicolon_pause_ms,
                            )
                            if use_ssml
                            else None
                        )
                        audio_tensor = _apply_tts_safe(
                            model,
                            text=clean_text,
                            ssml_text=ssml,
                            speaker=chosen_speaker,
                            sample_rate=native_sr,
                        )
                        if audio_tensor is None:
                            wav = np.zeros(0, dtype=np.float32)
                        else:
                            wav = audio_tensor.detach().cpu().numpy().astype(np.float32)

            # Индивидуальная нуль-фазовая очистка выполняется на CPU уже на numpy-массиве,
            # поэтому GPU-блокировка CUDA_LOCK освобождается сразу после генерации.
            if wav.size > 0:
                wav = apply_silero_voice_cleanup(wav, native_sr, chosen_speaker)

            elapsed = round(time.perf_counter() - started, 3)

            self._cache[cache_key] = (wav, native_sr)
            while len(self._cache) > self._cache_capacity:
                self._cache.popitem(last=False)

            return wav.copy(), native_sr, elapsed
