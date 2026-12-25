"""Двухступенчатая верификация качества студийного TTS (Этап 3.3, MIT).

Защищает от типичных сбоев LLM-TTS (проглатывание слов, зацикливание, обрыв хвоста,
аномальная тишина) при минимальной нагрузке на железо (0 МБ VRAM):
- Ступень 1 (0 мс, CPU): быстрая акустическая эвристика «секунд на слог» + доля тишины +
  детектор периодического зацикливания. Отсекает ~90% явных сбоев мгновенно.
- Ступень 2 (CPU, ~30–60 мс на фразу): русскоязычная модель GigaAM-v3-CTC (Сбер, MIT)
  через лёгкий onnx-asr (MIT) поверх ONNX Runtime (CPUExecutionProvider, 0 МБ VRAM).
  В режиме 'fast' вызывается только для подозрительных сегментов, в 'strict' — для всех.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio_utils import resample_audio, to_mono_float32
from .config import ASR_MODELS_DIR

_VOWELS_RE = re.compile(r"[аеёиоуыэюяaeiouy]", re.IGNORECASE)
_NON_WORD_RE = re.compile(r"[^а-яa-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
logger = logging.getLogger("reederfb.asr")


@dataclass(frozen=True)
class AsrVerificationResult:
    """Итог 2-ступенчатой проверки синтезированного сегмента."""

    ok: bool
    stage: int  # 0=off, 1=heuristic, 2=gigaam_asr
    reason: str = ""
    sec_per_syllable: float = 0.0
    silence_ratio: float = 0.0
    wer: float | None = None
    cer: float | None = None
    recognized_text: str = ""


def _normalize_for_compare(text: str) -> str:
    """Нормализует русский текст для честного сравнения WER/CER (без ударений '+', ё->е, без пунктуации)."""
    cleaned = (text or "").replace("+", "").lower().replace("ё", "е").replace("-", " ")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _levenshtein(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    """Вычисляет классическое расстояние Левенштейна за O(min(N, M)) по памяти."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_russian_wer_cer(expected_text: str, recognized_text: str) -> tuple[float, float]:
    """Возвращает (WER, CER) между исходным и распознанным русским текстом."""
    ref = _normalize_for_compare(expected_text)
    hyp = _normalize_for_compare(recognized_text)
    if not ref:
        return 0.0, 0.0
    if not hyp:
        return 1.0, 1.0

    ref_words = ref.split()
    hyp_words = hyp.split()
    wer = _levenshtein(ref_words, hyp_words) / float(max(1, len(ref_words)))
    cer = _levenshtein(ref.replace(" ", ""), hyp.replace(" ", "")) / float(max(1, len(ref.replace(" ", ""))))
    return round(wer, 4), round(cer, 4)


def _detect_energy_loop(audio: np.ndarray, sr: int) -> bool:
    """Выявляет характерное зацикливание LLM-TTS по высокой автокорреляции огибающей RMS."""
    if audio.size < int(sr * 2.6):
        return False
    frame = max(1, int(sr * 0.05))  # шаг 50 мс
    n_frames = audio.size // frame
    if n_frames < 40:
        return False
    trimmed = audio[: n_frames * frame].reshape(n_frames, frame)
    env = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-10)
    env = env - float(np.mean(env))
    denom = float(np.dot(env, env))
    if denom < 1e-7:
        return False
    # Проверяем повторы с периодом 0.40..1.25 с (8..25 кадров по 50 мс).
    max_corr = 0.0
    for lag in range(8, min(26, n_frames // 2)):
        c = float(np.dot(env[:-lag], env[lag:])) / denom
        if c > max_corr:
            max_corr = c
    return max_corr > 0.88


def check_stage1_heuristics(
    audio: np.ndarray,
    sr: int,
    expected_text: str,
    *,
    rate_mult: float = 1.0,
) -> tuple[bool, str, float, float]:
    """Ступень 1 (0 мс): проверяет длительность на слог, долю тишины и зацикливание."""
    mono = to_mono_float32(audio)
    if mono.size == 0 or sr <= 0:
        return False, "пустое аудио", 0.0, 1.0

    dur_sec = float(mono.size) / float(sr)
    active_mask = np.abs(mono) >= 0.004
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return False, "пустое аудио (тишина)", 0.0, 1.0

    # Считаем темп по активному речевому участку без краевых пауз CosyVoice3, чтобы короткие ремарки не отсеивались.
    active_span = int(active_idx[-1]) - int(active_idx[0]) + 1
    active_dur_sec = max(0.05, float(active_span) / float(sr))

    clean = (expected_text or "").replace("+", "")
    syllables = max(1, len(_VOWELS_RE.findall(clean)))
    sec_per_syl = active_dur_sec / float(syllables)
    silence_ratio = float(np.mean(~active_mask))

    rm = max(0.7, min(1.4, float(rate_mult)))
    min_sps = (0.045 if syllables <= 3 else 0.065) / rm
    if syllables <= 3:
        max_sps = 0.85 / rm
    elif syllables <= 6:
        max_sps = 0.58 / rm
    else:
        max_sps = 0.44 / rm

    if sec_per_syl < min_sps:
        return False, f"слишком коротко ({sec_per_syl:.3f} с/слог)", round(sec_per_syl, 3), round(silence_ratio, 3)
    if sec_per_syl > max_sps:
        return False, f"слишком длинно ({sec_per_syl:.3f} с/слог)", round(sec_per_syl, 3), round(silence_ratio, 3)
    if dur_sec > 1.3 and silence_ratio > 0.65:
        return False, f"избыток тишины ({int(silence_ratio * 100)}%)", round(sec_per_syl, 3), round(silence_ratio, 3)
    if _detect_energy_loop(mono, sr):
        return False, "обнаружено зацикливание речи", round(sec_per_syl, 3), round(silence_ratio, 3)

    return True, "", round(sec_per_syl, 3), round(silence_ratio, 3)


class GigaAmAsrVerifier:
    """Потокобезопасный CPU-верификатор на базе GigaAM-v3-CTC (MIT, onnx-asr, 0 МБ VRAM)."""

    def __init__(self, model_name: str = "gigaam-v3-ctc") -> None:
        self._lock = threading.RLock()
        self._model_name = model_name
        self._model: Any = None

    def is_available(self) -> bool:
        """Проверяет, установлен ли пакет onnx_asr в текущем Python-окружении."""
        try:
            import onnx_asr  # noqa: F401

            return True
        except ImportError:
            return False

    def get_status(self) -> dict[str, Any]:
        """Возвращает статус готовности локальной модели GigaAM-v3-CTC."""
        cached = ASR_MODELS_DIR.is_dir() and any(ASR_MODELS_DIR.rglob("*.onnx"))
        return {
            "package_installed": self.is_available(),
            "model_name": self._model_name,
            "model_cached": cached,
            "loaded": self._model is not None,
            "device": "CPU (ONNX Runtime, 0 МБ VRAM)",
            "license": "MIT",
        }

    def _find_local_onnx_dir(self) -> str | None:
        """Ищет уже скачанную локальную папку с .onnx весами GigaAM внутри каталога models/asr/ проекта."""
        if not ASR_MODELS_DIR.is_dir():
            return None
        direct_dir = ASR_MODELS_DIR / self._model_name
        if direct_dir.is_dir() and any(direct_dir.glob("*.onnx")):
            return str(direct_dir)
        # Ищем локальный снимок HuggingFace внутри models/asr/_hf_cache/.../snapshots/<hash>/*.onnx
        # для полностью офлайн-загрузки без сетевых запросов и без кэша C:\Users\...\.cache.
        for onnx_file in sorted(ASR_MODELS_DIR.rglob("*.onnx")):
            if "v3_ctc" in onnx_file.name.lower() or "gigaam" in str(onnx_file).lower():
                return str(onnx_file.parent)
        first_onnx = next(ASR_MODELS_DIR.rglob("*.onnx"), None)
        return str(first_onnx.parent) if first_onnx is not None else None

    def ensure_loaded(self) -> Any:
        """Загружает GigaAM-v3-CTC на CPU (строго офлайн при наличии локальных весов в models/asr/)."""
        with self._lock:
            if self._model is not None:
                return self._model
            import onnx_asr

            ASR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            local_onnx_dir = self._find_local_onnx_dir()
            if local_onnx_dir:
                self._model = onnx_asr.load_model(
                    self._model_name,
                    path=local_onnx_dir,
                    providers=["CPUExecutionProvider"],
                )
                logger.info(
                    "Загружен ASR-верификатор %s из %s за %.2f с",
                    self._model_name,
                    local_onnx_dir,
                    time.perf_counter() - t0,
                )
                return self._model

            # Первичное скачивание (если модели ещё нет в models/asr/): перенаправляем кэш HF локально.
            prev_hf_cache = os.environ.get("HF_HUB_CACHE")
            try:
                os.environ["HF_HUB_CACHE"] = str(ASR_MODELS_DIR / "_hf_cache")
                self._model = onnx_asr.load_model(
                    self._model_name,
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                logger.exception("Не удалось загрузить ASR-модель %s", self._model_name)
                raise
            finally:
                if prev_hf_cache is None:
                    os.environ.pop("HF_HUB_CACHE", None)
                else:
                    os.environ["HF_HUB_CACHE"] = prev_hf_cache
            logger.info("Загружен ASR-верификатор %s (HF-кэш) за %.2f с", self._model_name, time.perf_counter() - t0)
            return self._model

    def unload(self) -> None:
        """Выгружает ONNX-сессию ASR из RAM по окончании пакетного экспорта."""
        with self._lock:
            if self._model is not None:
                self._model = None
                logger.info("ASR-верификатор %s выгружен из RAM", self._model_name)

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        """Распознаёт русский текст из моно float32 сигнала (автоматический ресемплинг в 16 кГц)."""
        mono = to_mono_float32(audio)
        if mono.size == 0 or sr <= 0:
            return ""
        audio_16k, _ = resample_audio(mono, sr, 16000)
        with self._lock:
            model = self.ensure_loaded()
            res = model.recognize(audio_16k.astype(np.float32, copy=False), sample_rate=16000)
        if isinstance(res, str):
            return res.strip()
        if isinstance(res, list):
            return " ".join(str(x) for x in res).strip()
        return str(res or "").strip()

    def verify_segment(
        self,
        audio: np.ndarray,
        sr: int,
        expected_text: str,
        *,
        mode: str = "fast",
        rate_mult: float = 1.0,
        wer_threshold: float = 0.28,
        cer_threshold: float = 0.20,
    ) -> AsrVerificationResult:
        """Выполняет 2-ступенчатую проверку сегмента речи.

        mode:
        - 'off': проверка отключена;
        - 'fast': Ступень 1 (0 мс) + Ступень 2 (GigaAM-v3-CTC) только при подозрении;
        - 'strict': Ступень 1 + обязательная сверка каждого сегмента через GigaAM-v3-CTC.
        """
        m = (mode or "fast").strip().lower()
        if m == "off":
            return AsrVerificationResult(ok=True, stage=0)

        s1_ok, s1_reason, sps, sil = check_stage1_heuristics(
            audio, sr, expected_text, rate_mult=rate_mult
        )
        if m == "fast" and s1_ok:
            return AsrVerificationResult(
                ok=True,
                stage=1,
                sec_per_syllable=sps,
                silence_ratio=sil,
            )

        # Ступень 2: запускаем GigaAM-v3-CTC для точной текстовой сверки.
        if not self.is_available():
            return AsrVerificationResult(
                ok=s1_ok,
                stage=1,
                reason=s1_reason,
                sec_per_syllable=sps,
                silence_ratio=sil,
            )

        recognized = self.transcribe(audio, sr)
        wer, cer = compute_russian_wer_cer(expected_text, recognized)
        # Для сверхкоротких фраз (1–2 слова) даём мягкий допуск CER, чтобы 1 буква не вызывала ложный ретрай.
        word_count = len(_normalize_for_compare(expected_text).split())
        eff_cer_thr = max(cer_threshold, 0.25) if word_count <= 2 else cer_threshold
        # Считаем сегмент валидным, если WER или CER укладываются в порог (защита от дефисов/слитных слов).
        passed = (wer <= wer_threshold) or (cer <= eff_cer_thr)
        reason = "" if passed else (
            f"ASR расхождение WER={int(wer * 100)}% CER={int(cer * 100)}%"
            + (f" ({s1_reason})" if s1_reason else "")
        )
        if not passed:
            logger.warning(
                "ASR-брак: %s | sps=%.3f | ожидалось=%r | распознано=%r",
                reason,
                sps,
                expected_text[:70],
                recognized[:70],
            )
        return AsrVerificationResult(
            ok=passed,
            stage=2,
            reason=reason,
            sec_per_syllable=sps,
            silence_ratio=sil,
            wer=wer,
            cer=cer,
            recognized_text=recognized,
        )


# Глобальный потокобезопасный экземпляр верификатора для Windows-бэкенда.
shared_asr_verifier = GigaAmAsrVerifier()
