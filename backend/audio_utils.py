"""Модуль голосовой DSP-обработки и экспорта аудиокниг для reederFB.

Расширенная DSP-цепочка для улучшения разборчивости и тембра речи:
- 4-полосный параметрический эквалайзер RBJ (теплота, тело, чёткость, воздух);
- фильтр среза низов (High-Pass);
- мягкий голосовой компрессор;
- сдвиг высоты Pitch Shift (полутона);
- эффект робота / ИИ (гребенчатый резонатор + кольцевая модуляция);
- склейка абзацев главы с паузами в единый WAV-файл аудиокниги.
"""

from __future__ import annotations

import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

try:
    from scipy.signal import lfilter, resample_poly, sosfilt
except ImportError:  # pragma: no cover
    lfilter = None
    resample_poly = None
    sosfilt = None


@dataclass
class VoiceDSPConfig:
    """Параметры голосового эквалайзера и эффектов тембра."""

    enabled: bool = False
    highpass_hz: int = 80
    low_db: float = 0.0
    mid_db: float = 0.0
    presence_db: float = 0.0
    air_db: float = 0.0
    compression: int = 0
    pitch_semitones: float = 0.0
    robot_amount: int = 0


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Приводит входной аудиомассив к одномерному моно float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] <= 2 and arr.shape[1] > 2 else -1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _make_sos(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> np.ndarray:
    """Формирует нормализованную SOS-секцию биквадратного фильтра."""
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_highpass(freq: float, sr: int, q: float = 0.7071) -> np.ndarray:
    """Фильтр верхних частот 2-го порядка для среза низкочастотного гула."""
    w0 = 2.0 * math.pi * min(max(freq, 20.0), sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    return _make_sos(
        (1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0,
        1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha,
    )


def _biquad_lowshelf(freq: float, gain_db: float, sr: int, slope: float = 0.85) -> np.ndarray:
    """Низкочастотный шельф (180 Гц) для управления теплотой и глубиной голоса."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(max(freq, 30.0), sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0)
    tsa = 2.0 * math.sqrt(a_amp) * alpha
    return _make_sos(
        a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + tsa),
        2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
        a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - tsa),
        (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + tsa,
        -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0),
        (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - tsa,
    )


def _biquad_highshelf(freq: float, gain_db: float, sr: int, slope: float = 0.85) -> np.ndarray:
    """Высокочастотный шельф (8 кГц) для управления яркостью и шипящими."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(max(freq, 1000.0), sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0)
    tsa = 2.0 * math.sqrt(a_amp) * alpha
    return _make_sos(
        a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + tsa),
        -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0),
        a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - tsa),
        (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + tsa,
        2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0),
        (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - tsa,
    )


def _biquad_peaking(freq: float, gain_db: float, sr: int, q: float = 1.1) -> np.ndarray:
    """Колоколообразный параметрический фильтр (500 Гц / 2.8 кГц)."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(max(freq, 40.0), sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    return _make_sos(
        1.0 + alpha * a_amp, -2.0 * cos_w0, 1.0 - alpha * a_amp,
        1.0 + alpha / a_amp, -2.0 * cos_w0, 1.0 - alpha / a_amp,
    )


def apply_equalizer(audio: np.ndarray, sr: int, cfg: VoiceDSPConfig) -> np.ndarray:
    """Применяет каскад биквадратных фильтров эквалайзера."""
    if sosfilt is None or audio.size == 0:
        return audio

    sections: list[np.ndarray] = []
    if cfg.highpass_hz >= 30:
        sections.append(_biquad_highpass(float(cfg.highpass_hz), sr))
    if abs(cfg.low_db) >= 0.1:
        sections.append(_biquad_lowshelf(180.0, float(cfg.low_db), sr))
    if abs(cfg.mid_db) >= 0.1:
        sections.append(_biquad_peaking(500.0, float(cfg.mid_db), sr, q=1.15))
    if abs(cfg.presence_db) >= 0.1:
        sections.append(_biquad_peaking(2800.0, float(cfg.presence_db), sr, q=1.05))
    if abs(cfg.air_db) >= 0.1:
        sections.append(_biquad_highshelf(8000.0, float(cfg.air_db), sr))

    if not sections:
        return audio
    return sosfilt(np.vstack(sections), audio.astype(np.float64)).astype(np.float32)


def apply_compressor(audio: np.ndarray, sr: int, amount_pct: int) -> np.ndarray:
    """Мягкий голосовой компрессор для плотного, ровного книжного звучания."""
    amount = max(0.0, min(100.0, float(amount_pct))) / 100.0
    if amount <= 0.01 or audio.size == 0:
        return audio

    rectified = np.abs(audio).astype(np.float64)
    alpha = 1.0 - math.exp(-1.0 / max(1.0, sr * 0.012))
    env = lfilter([alpha], [1.0, -(1.0 - alpha)], rectified) if lfilter is not None else rectified

    threshold_db = -12.0 - 14.0 * amount
    ratio = 1.0 + 4.5 * amount
    env_db = 20.0 * np.log10(np.maximum(env, 1e-6))
    over_db = np.maximum(0.0, env_db - threshold_db)
    gain_linear = (10.0 ** (-(over_db * (1.0 - 1.0 / ratio)) / 20.0)).astype(np.float32)

    drive = 1.0 + 0.5 * amount
    compressed = np.tanh((audio * gain_linear) * drive) / math.tanh(drive)
    return compressed.astype(np.float32, copy=False)


def apply_pitch_shift(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Сдвигает высоту голоса в полутонах без изменения темпа чтения."""
    shift = max(-8.0, min(8.0, float(semitones)))
    if abs(shift) < 0.05 or audio.size < 256:
        return audio
    try:
        import librosa

        return np.asarray(librosa.effects.pitch_shift(y=audio.astype(np.float32), sr=sr, n_steps=shift), dtype=np.float32)
    except Exception:
        return audio


def apply_robot_effect(audio: np.ndarray, sr: int, amount_pct: int) -> np.ndarray:
    """Добавляет металлический кибер-резонанс и деликатную кольцевую модуляцию."""
    amount = max(0.0, min(100.0, float(amount_pct))) / 100.0
    if amount <= 0.01 or audio.size == 0 or lfilter is None:
        return audio

    x = audio.astype(np.float64)
    d1 = max(8, int(round(sr * 0.0062)))
    a1 = np.zeros(d1 + 1, dtype=np.float64)
    a1[0], a1[d1] = 1.0, -(0.42 + 0.30 * amount)
    comb1 = lfilter([1.0], a1, x)

    d2 = max(10, int(round(sr * 0.0089)))
    a2 = np.zeros(d2 + 1, dtype=np.float64)
    a2[0], a2[d2] = 1.0, -(0.35 + 0.25 * amount)
    comb2 = lfilter([1.0], a2, x)

    t = np.arange(x.size, dtype=np.float64) / float(sr)
    mod_depth = 0.18 + 0.42 * amount
    robot_wet = (0.55 * comb1 + 0.45 * comb2) * ((1.0 - mod_depth) + mod_depth * np.sin(2.0 * math.pi * 44.0 * t))

    dry_rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
    wet_rms = float(np.sqrt(np.mean(robot_wet * robot_wet)) + 1e-8)
    robot_wet = robot_wet * (dry_rms / wet_rms)
    mix = 0.35 + 0.55 * amount
    return ((1.0 - mix) * x + mix * robot_wet).astype(np.float32)


def trim_silence(audio: np.ndarray, sr: int, threshold_db: float = -42.0, pad_ms: int = 60) -> np.ndarray:
    """Обрезает лишнюю тишину по краям абзаца с плавным 5 мс фейдом."""
    if audio.size == 0:
        return audio
    threshold = 10.0 ** (threshold_db / 20.0)
    non_silent = np.flatnonzero(np.abs(audio) > threshold)
    if non_silent.size == 0:
        return audio

    pad_samples = int(sr * max(0, pad_ms) / 1000.0)
    start = max(0, int(non_silent[0]) - pad_samples)
    end = min(audio.size, int(non_silent[-1]) + pad_samples + 1)
    trimmed = audio[start:end].copy()

    fade = min(int(sr * 0.005), trimmed.size // 4)
    if fade > 1:
        trimmed[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        trimmed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return trimmed


def normalize_peak(audio: np.ndarray, target_dbfs: float = -1.5) -> np.ndarray:
    """Нормализует пиковый уровень сигнала к target_dbfs."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio
    return np.clip(audio * ((10.0 ** (target_dbfs / 20.0)) / peak), -1.0, 1.0).astype(np.float32, copy=False)


def _k_weighting_sos(sr: int) -> np.ndarray:
    """Формирует 2-ступенчатый K-weighting фильтр по стандарту ITU-R BS.1770-4.

    Для 48 кГц используются точные табличные коэффициенты стандарта BS.1770-4;
    для остальных частот (24 / 22.05 кГц) применяется аппроксимация биквадами RBJ
    (+4 дБ high-shelf на 1681 Гц + high-pass 2-го порядка на 38 Гц).
    """
    if sr == 48000:
        stage1 = np.array(
            [[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585]],
            dtype=np.float64,
        )
        stage2 = np.array(
            [[1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]],
            dtype=np.float64,
        )
        return np.vstack([stage1, stage2])
    return np.vstack([
        _biquad_highshelf(1681.97, 4.0, sr, slope=0.7071),
        _biquad_highpass(38.13, sr, q=0.5003),
    ])


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Измеряет воспринимаемую интегральную громкость моно-сигнала в LUFS (ITU-R BS.1770-4).

    Для длинных фрагментов (>= 400 мс) выполняется двухступенчатое гейтирование блоками
    по 400 мс с шагом 100 мс (абсолютный порог -70 LUFS, относительный -10 LU).
    Для коротких реплик (< 400 мс) рассчитывается средняя K-взвешенная энергия активных сэмплов.
    """
    if audio.size == 0 or sr <= 0:
        return -70.0

    x = to_mono_float32(audio).astype(np.float64)
    if sosfilt is not None:
        weighted = sosfilt(_k_weighting_sos(sr), x)
    else:
        weighted = x

    block_len = max(1, int(round(sr * 0.40)))
    hop_len = max(1, int(round(sr * 0.10)))

    if weighted.size < block_len:
        # Короткая реплика (например, одно слово): оцениваем активную часть выше -45 dBFS.
        active = weighted[np.abs(weighted) > 0.0056]
        mean_sq = float(np.mean(active * active)) if active.size >= 32 else float(np.mean(weighted * weighted))
        if mean_sq <= 1e-12:
            return -70.0
        return float(-0.691 + 10.0 * math.log10(mean_sq))

    sq = weighted * weighted
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, weighted.size - block_len + 1, hop_len)
    block_powers = (csum[starts + block_len] - csum[starts]) / float(block_len)

    # Абсолютный порог -70 LUFS соответствует средней мощности ~10^((-70 + 0.691)/10).
    abs_thr = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated_abs = block_powers[block_powers > abs_thr]
    if gated_abs.size == 0:
        return -70.0

    # Относительный порог: на 10 LU ниже среднего по прошедшим абсолютный гейт блокам.
    rel_thr = float(np.mean(gated_abs)) * (10.0 ** (-10.0 / 10.0))
    gated_rel = gated_abs[gated_abs > rel_thr]
    final_power = float(np.mean(gated_rel)) if gated_rel.size > 0 else float(np.mean(gated_abs))
    if final_power <= 1e-12:
        return -70.0
    return float(-0.691 + 10.0 * math.log10(final_power))


def soft_true_peak_limit(audio: np.ndarray, ceiling_dbfs: float = -1.0) -> np.ndarray:
    """Мягко ограничивает пики до ceiling_dbfs с плавным tanh-коленом без цифрового клиппинга."""
    if audio.size == 0:
        return audio
    ceiling = float(10.0 ** (ceiling_dbfs / 20.0))
    peak = float(np.max(np.abs(audio)))
    if peak <= ceiling:
        return audio.astype(np.float32, copy=False)

    # Ниже порога knee сигнал остаётся абсолютно линейным, выше — плавно сжимается к ceiling.
    knee = ceiling * 0.85
    headroom = max(1e-4, ceiling - knee)
    abs_x = np.abs(audio).astype(np.float64)
    sign_x = np.sign(audio).astype(np.float64)
    over = np.maximum(0.0, abs_x - knee)
    limited = np.where(abs_x <= knee, abs_x, knee + headroom * np.tanh(over / headroom))
    return (sign_x * np.minimum(limited, ceiling)).astype(np.float32)


def normalize_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -18.0,
    true_peak_dbfs: float = -1.0,
    max_gain_db: float = 14.0,
    min_gain_db: float = -14.0,
) -> np.ndarray:
    """Выравнивает воспринимаемую громкость фрагмента до target_lufs с защитой True Peak.

    Обеспечивает ровное звучание разных дикторов (Silero v5 и ONNX VITS),
    многоголосых реплик в «Аудиоспектакле» и экспортируемых глав аудиокниги.
    """
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        return audio

    measured = measure_lufs(audio, sr)
    if measured <= -65.0:
        return normalize_peak(audio, target_dbfs=-3.0)

    gain_db = max(min_gain_db, min(max_gain_db, float(target_lufs) - measured))
    scaled = (audio * float(10.0 ** (gain_db / 20.0))).astype(np.float32, copy=False)
    return soft_true_peak_limit(scaled, ceiling_dbfs=true_peak_dbfs)


# Допустимые эмоциональные стили реплик для «Аудиоспектакля» (синхронно с Android и LLM-режиссёром).
VALID_EMOTIONS: frozenset[str] = frozenset({"neutral", "whisper", "angry", "sad", "excited", "thought"})

# Смещение целевой громкости LUFS относительно базовых -18.0 LUFS для естественной динамики сцен.
_EMOTION_LUFS_OFFSET: dict[str, float] = {
    "neutral": 0.0,
    "whisper": -4.0,
    "angry": 1.6,
    "sad": -1.5,
    "excited": 0.8,
    "thought": -1.8,
}


def get_emotion_target_lufs(emotion: str, base_lufs: float = -18.0) -> float:
    """Возвращает целевой уровень LUFS для заданной эмоции реплики."""
    emo = (emotion or "neutral").strip().lower()
    return float(base_lufs) + _EMOTION_LUFS_OFFSET.get(emo, 0.0)


def apply_emotion_style(audio: np.ndarray, sr: int, emotion: str = "neutral") -> np.ndarray:
    """Применяет акустический профиль эмоции к реплике поверх базового TTS (Silero / ONNX).

    Профили полностью синхронизированы с Android VoiceDspProcessor.applyEmotionStyle:
    - whisper: срез низов 240 Гц, подъём воздушных частот 5.5 кГц, мягкое придыхание по огибающей, замедление 0.94x;
    - angry: акцент 2.8 кГц, плотный низ, напряжённый WSOLA-контур (+0.65 ст, темп 1.06x) и мягкое насыщение;
    - sad: приглушение верхов 6 кГц, плавный спад тона (-0.65 ст) и замедление 0.90x;
    - excited: яркость 2.8/8 кГц, живой восходящий контур (+0.4..+0.85 ст, темп 1.05x);
    - thought: узкий фокус (HPF 170 Гц, LPF-шельф 7 кГц) и камерная микрореверберация внутреннего монолога.
    """
    emo = (emotion or "neutral").strip().lower()
    if audio.size < 256 or emo == "neutral" or emo not in VALID_EMOTIONS:
        return audio

    from .intonation import apply_wsola_pitch_contour

    x = to_mono_float32(audio)

    if emo == "whisper":
        out = apply_wsola_pitch_contour(x, sr, [(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.94), (1.0, 0.94)])
        out64 = out.astype(np.float64)
        if sosfilt is not None:
            sos = np.vstack([
                _biquad_highpass(240.0, sr, q=0.7071),
                _biquad_lowshelf(180.0, -5.0, sr, slope=0.85),
                _biquad_highshelf(5500.0, 4.5, sr, slope=0.85),
            ])
            out64 = sosfilt(sos, out64)
        # Добавляем лёгкое придыхание, строго привязанное к огибающей речи (детерминированный шум).
        alpha = 1.0 - math.exp(-1.0 / max(1.0, sr * 0.015))
        env = lfilter([alpha], [1.0, -(1.0 - alpha)], np.abs(out64)) if lfilter is not None else np.abs(out64)
        rng = np.random.default_rng(42)
        noise = rng.standard_normal(out64.size)
        if sosfilt is not None:
            noise = sosfilt(_biquad_highpass(2200.0, sr, q=0.7071), noise)
        noise = noise / (float(np.std(noise)) + 1e-6)
        out64 = out64 * 0.94 + noise * env * 0.14
        return out64.astype(np.float32)

    if emo == "angry":
        out = apply_wsola_pitch_contour(
            x,
            sr,
            [(0.0, 0.35), (0.35, 0.70), (0.80, 0.60), (1.0, 0.30)],
            [(0.0, 1.06), (1.0, 1.05)],
        )
        out64 = out.astype(np.float64)
        if sosfilt is not None:
            sos = np.vstack([
                _biquad_lowshelf(180.0, 1.8, sr, slope=0.85),
                _biquad_peaking(2800.0, 3.2, sr, q=1.0),
            ])
            out64 = sosfilt(sos, out64)
        # Мягкое насыщение (tanh drive) для выразительного напряжения голоса без клиппинга.
        drive = 1.35
        out64 = np.tanh(out64 * drive) / math.tanh(drive)
        return out64.astype(np.float32)

    if emo == "sad":
        out = apply_wsola_pitch_contour(
            x,
            sr,
            [(0.0, -0.10), (0.55, -0.30), (1.0, -0.70)],
            [(0.0, 0.91), (0.75, 0.89), (1.0, 0.85)],
        )
        out64 = out.astype(np.float64)
        if sosfilt is not None:
            out64 = sosfilt(_biquad_highshelf(6000.0, -2.8, sr, slope=0.85), out64)
        return out64.astype(np.float32)

    if emo == "excited":
        out = apply_wsola_pitch_contour(
            x,
            sr,
            [(0.0, 0.35), (0.40, 0.85), (0.80, 0.55), (1.0, 0.30)],
            [(0.0, 1.05), (1.0, 1.04)],
        )
        out64 = out.astype(np.float64)
        if sosfilt is not None:
            sos = np.vstack([
                _biquad_peaking(2800.0, 1.8, sr, q=1.05),
                _biquad_highshelf(8000.0, 1.5, sr, slope=0.85),
            ])
            out64 = sosfilt(sos, out64)
        return out64.astype(np.float32)

    if emo == "thought":
        out64 = x.astype(np.float64)
        if sosfilt is not None:
            sos = np.vstack([
                _biquad_highpass(170.0, sr, q=0.7071),
                _biquad_highshelf(7000.0, -2.0, sr, slope=0.85),
            ])
            out64 = sosfilt(sos, out64)
        # Четыре некратных ранних отражения (24/43/67/95 мс) создают эффект «внутреннего голоса».
        wet = np.zeros_like(out64)
        for delay_sec, gain in ((0.024, 0.42), (0.043, 0.32), (0.067, 0.22), (0.095, 0.14)):
            d = int(round(sr * delay_sec))
            if 0 < d < out64.size:
                wet[d:] += out64[:-d] * gain
        if sosfilt is not None:
            wet = sosfilt(_biquad_highpass(220.0, sr), wet)
        return (0.76 * out64 + 0.24 * wet).astype(np.float32)

    return x


def _apply_subtle_chamber_reverb(audio: np.ndarray, sr: int, mix: float = 0.11) -> np.ndarray:
    """Добавляет деликатный камерный оттенок (ранние отражения) для эпиграфов и цитат."""
    if audio.size < 256 or mix <= 0.0:
        return audio
    x = audio.astype(np.float64)
    wet = np.zeros_like(x)
    # Три коротких некратных отражения (19, 33, 51 мс) с мягким затуханием без гула.
    taps = ((0.019, 0.45), (0.033, 0.30), (0.051, 0.18))
    for delay_sec, gain in taps:
        d = int(round(sr * delay_sec))
        if 0 < d < x.size:
            wet[d:] += x[:-d] * gain
    if sosfilt is not None:
        wet = sosfilt(_biquad_highpass(160.0, sr), wet)
    return ((1.0 - mix) * x + mix * wet).astype(np.float32)


def apply_block_acoustic_style(
    audio: np.ndarray,
    sr: int,
    block_type: str = "prose",
    stanza_end: bool = False,
) -> np.ndarray:
    """Применяет художественную подачу в зависимости от типа текстового блока FB2.

    - poem: мягкий стихотворный темп и каденция на конце строфы (WSOLA);
    - epigraph / cite: лёгкий срез низов + деликатный камерный оттенок для отличия от прозы.
    """
    bt = (block_type or "prose").strip().lower()
    if audio.size < 256 or bt in ("prose", "title"):
        return audio

    if bt == "poem":
        from .intonation import apply_poetic_pacing

        return apply_poetic_pacing(audio, sr, stanza_end=stanza_end)

    if bt in ("epigraph", "cite"):
        out = audio.astype(np.float64)
        if sosfilt is not None:
            out = sosfilt(_biquad_highpass(125.0, sr), out)
        return _apply_subtle_chamber_reverb(out.astype(np.float32), sr, mix=0.11)

    return audio


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
    """Выполняет полифазный ресемплинг аудио при необходимости."""
    if target_sr <= 0 or target_sr == orig_sr or audio.size == 0:
        return audio, orig_sr
    if resample_poly is not None:
        gcd = math.gcd(int(orig_sr), int(target_sr))
        res = resample_poly(audio, int(target_sr) // gcd, int(orig_sr) // gcd).astype(np.float32)
        return np.clip(res, -1.0, 1.0), int(target_sr)
    return audio, orig_sr


def postprocess_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = 48000,
    dsp: VoiceDSPConfig | None = None,
    block_type: str = "prose",
    stanza_end: bool = False,
    target_lufs: float | None = -18.0,
    preserve_dynamics: bool = False,
) -> Tuple[np.ndarray, int]:
    """Прогоняет озвученный абзац через DSP-цепочку, художественный стиль блока и LUFS-мастеринг."""
    out = to_mono_float32(audio)
    if dsp is not None and dsp.enabled and out.size > 0:
        if abs(dsp.pitch_semitones) >= 0.05:
            out = apply_pitch_shift(out, orig_sr, dsp.pitch_semitones)
        if dsp.robot_amount > 0:
            out = apply_robot_effect(out, orig_sr, dsp.robot_amount)
        out = apply_equalizer(out, orig_sr, dsp)
        if dsp.compression > 0:
            out = apply_compressor(out, orig_sr, dsp.compression)

    # Применяем поэтический ритм (<poem>) или камерную подачу (<epigraph>/<cite>).
    if out.size > 0 and block_type not in ("prose", "title"):
        out = apply_block_acoustic_style(out, orig_sr, block_type=block_type, stanza_end=stanza_end)

    out = trim_silence(out, orig_sr, pad_ms=60)
    if preserve_dynamics:
        # Сохраняем посегментный баланс эмоций (например, шёпот -22 LUFS + автор -18 LUFS).
        out = soft_true_peak_limit(out, ceiling_dbfs=-1.0)
    elif target_lufs is not None:
        bt = (block_type or "prose").strip().lower()
        # Эпиграфы и цитаты звучат на 1.2 LU мягче, заголовки — на 0.5 LU собраннее.
        eff_lufs = float(target_lufs)
        if bt in ("epigraph", "cite"):
            eff_lufs -= 1.2
        elif bt == "title":
            eff_lufs += 0.5
        out = normalize_lufs(out, orig_sr, target_lufs=eff_lufs, true_peak_dbfs=-1.0)
    else:
        out = normalize_peak(out, target_dbfs=-1.5)
    return resample_audio(out, orig_sr, target_sr)


def encode_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Кодирует float32 моно-сигнал в байты WAV (PCM 16-bit) для потоковой отдачи по HTTP."""
    mono = np.clip(to_mono_float32(audio), -1.0, 1.0)
    pcm16 = (mono * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def save_wav_file(path: Path, audio: np.ndarray, sample_rate: int) -> float:
    """Сохраняет WAV-файл главы аудиокниги на диск и возвращает длительность в секундах."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mono = np.clip(to_mono_float32(audio), -1.0, 1.0)
    if sf is not None:
        sf.write(str(path), mono, sample_rate, subtype="PCM_16")
    else:
        path.write_bytes(encode_wav_bytes(mono, sample_rate))
    return round(float(mono.size) / float(sample_rate), 2) if sample_rate > 0 else 0.0
