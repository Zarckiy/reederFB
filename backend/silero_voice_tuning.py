"""Индивидуальная акустическая очистка и калибровка всех 24 встроенных голосов Silero v5 (MIT).

Удаляет характерный металлический звон вокодера (~2.5–4.0 и ~5.8 кГц), суб-гул и дребезжание,
избыточный ВЧ-песок/ультразвуковой алиасинг и резкие свистящие сибилянты («с», «щ», «ц»)
индивидуально для каждого диктора, сохраняя естественный тембр и различимость голосов.

Все профили полностью синхронизированы с Android VoiceDspProcessor.java.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .audio_utils import (
    _biquad_highpass,
    _biquad_highshelf,
    _biquad_lowshelf,
    _biquad_peaking,
    _make_sos,
    soft_true_peak_limit,
    to_mono_float32,
)

try:
    from scipy.signal import filtfilt, sosfilt, sosfiltfilt
except ImportError:  # pragma: no cover
    filtfilt = None
    sosfilt = None
    sosfiltfilt = None


@dataclass(frozen=True)
class SileroVoiceProfile:
    """Акустический профиль анти-звона, де-дребезга и выравнивания одного голоса Silero v5."""

    highpass_hz: float
    lowpass_hz: float
    notches: tuple[tuple[float, float, float], ...] = ()
    shelf_freq_hz: float = 7400.0
    shelf_gain_db: float = 0.0
    deess_amount: float = 0.0
    low_shelf_freq_hz: float = 220.0
    low_shelf_gain_db: float = 0.0


def _biquad_lowpass(freq: float, sr: int, q: float = 0.7071) -> np.ndarray:
    """Фильтр нижних частот 2-го порядка для мягкого подавления ВЧ-песка и алиасинга вокодера."""
    w0 = 2.0 * math.pi * min(max(freq, 200.0), sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    return _make_sos(
        (1.0 - cos_w0) / 2.0,
        1.0 - cos_w0,
        (1.0 - cos_w0) / 2.0,
        1.0 + alpha,
        -2.0 * cos_w0,
        1.0 - alpha,
    )


def _biquad_bandpass(freq: float, sr: int, q: float = 1.1) -> np.ndarray:
    """Полосовой фильтр постоянной пиковой амплитуды для split-band детекции сибилянтов."""
    w0 = 2.0 * math.pi * min(max(freq, 200.0), sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    return _make_sos(
        alpha,
        0.0,
        -alpha,
        1.0 + alpha,
        -2.0 * cos_w0,
        1.0 - alpha,
    )


# Калиброванные индивидуальные профили для всех 24 встроенных голосов Silero v5
# (11 женских + 13 мужских). Каждый вырез (freq_hz, gain_db, Q) настроен и проверен по замерам LTAS и ASR.
SILERO_VOICE_PROFILES: dict[str, SileroVoiceProfile] = {
    # --- Женские голоса (11) ---
    "ru_ekaterina": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=12600.0,
        notches=((5824.0, -5.4, 8.1), (3879.0, -2.1, 5.4), (9398.0, -1.6, 8.5)),
    ),
    "ru_vika": SileroVoiceProfile(
        highpass_hz=100.0,
        lowpass_hz=8600.0,
        notches=((1289.0, -4.5, 3.8), (3000.0, -5.8, 2.2), (4750.0, -4.5, 1.6), (5780.0, -6.8, 5.5)),
        shelf_freq_hz=6400.0,
        shelf_gain_db=-3.6,
        deess_amount=0.30,
        low_shelf_freq_hz=220.0,
        low_shelf_gain_db=1.0,
    ),
    "ru_oksana": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=9800.0,
        notches=((5789.0, -3.9, 8.0), (6539.0, -1.7, 8.5)),
        shelf_freq_hz=7400.0,
        shelf_gain_db=-4.8,
    ),
    "ru_karina": SileroVoiceProfile(
        highpass_hz=100.0,
        lowpass_hz=8300.0,
        notches=(
            (1210.0, -4.2, 3.8),
            (1750.0, -2.8, 2.6),
            (2015.0, -3.6, 3.4),
            (3110.0, -5.6, 5.2),
            (4115.0, -6.6, 5.8),
            (5790.0, -4.5, 5.5),
            (6780.0, -4.5, 4.5),
        ),
        shelf_freq_hz=6400.0,
        shelf_gain_db=-3.4,
        deess_amount=0.40,
        low_shelf_freq_hz=230.0,
        low_shelf_gain_db=2.0,
    ),
    "ru_albina": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=11900.0,
        notches=((5824.0, -5.5, 8.1), (4008.0, -3.1, 5.6), (3012.0, -1.9, 4.2)),
    ),
    "ru_alfia": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=12600.0,
        notches=((6620.0, -5.8, 6.6), (4055.0, -4.0, 5.6), (1805.0, -2.2, 3.2)),
    ),
    "ru_alfia2": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=12600.0,
        notches=((8550.0, -13.5, 8.8), (8840.0, -5.8, 6.2), (5812.0, -9.2, 8.0), (7280.0, -4.8, 7.0)),
    ),
    "ru_aigul": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=12200.0,
        notches=(
            (3996.0, -6.5, 6.2),
            (4325.0, -4.8, 6.2),
            (3100.0, -4.0, 4.4),
            (5940.0, -9.2, 6.2),
            (9305.0, -4.8, 8.5),
            (7150.0, -2.5, 7.0),
            (6540.0, -2.5, 7.5),
        ),
        shelf_freq_hz=7400.0,
        shelf_gain_db=-5.5,
        deess_amount=0.65,
    ),
    "ru_ramilia": SileroVoiceProfile(
        highpass_hz=98.0,
        lowpass_hz=8800.0,
        notches=((680.0, -2.5, 1.25), (1688.0, -1.8, 3.2), (2640.0, -3.0, 3.2), (3545.0, -4.4, 3.6), (5777.0, -3.2, 5.5)),
        shelf_freq_hz=6500.0,
        shelf_gain_db=-2.4,
        low_shelf_freq_hz=215.0,
        low_shelf_gain_db=0.8,
    ),
    "ru_zara": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=12600.0,
        notches=(
            (8550.0, -13.8, 8.6),
            (8820.0, -4.5, 7.0),
            (5810.0, -10.8, 7.6),
            (5450.0, -4.5, 7.2),
            (5121.0, -5.2, 6.8),
            (6586.0, -9.4, 6.8),
            (7195.0, -6.8, 7.2),
            (2953.0, -2.8, 4.8),
        ),
    ),
    "ru_zinaida": SileroVoiceProfile(
        highpass_hz=102.0,
        lowpass_hz=11900.0,
        notches=((2906.0, -9.8, 6.0), (5754.0, -10.2, 8.0), (4312.0, -2.0, 6.3)),
    ),
    # --- Мужские голоса (13) ---
    "ru_alexandr": SileroVoiceProfile(
        highpass_hz=92.0,
        lowpass_hz=12600.0,
        notches=((2694.0, -4.3, 3.8), (5791.0, -4.5, 8.0), (7148.0, -1.6, 8.5)),
    ),
    "ru_dmitriy": SileroVoiceProfile(
        highpass_hz=90.0,
        lowpass_hz=7300.0,
        notches=((1455.0, -3.2, 3.2), (3050.0, -4.4, 1.35), (5824.0, -4.4, 6.0), (6600.0, -3.6, 4.5)),
        shelf_freq_hz=6200.0,
        shelf_gain_db=-5.0,
        deess_amount=0.40,
        low_shelf_freq_hz=200.0,
        low_shelf_gain_db=0.0,
    ),
    "ru_igor": SileroVoiceProfile(
        highpass_hz=86.0,
        lowpass_hz=12600.0,
        notches=((1805.0, -5.8, 3.2), (2238.0, -1.9, 3.2)),
    ),
    "ru_roman": SileroVoiceProfile(
        highpass_hz=108.0,
        lowpass_hz=12600.0,
        notches=((5836.0, -6.7, 8.1), (4746.0, -2.9, 6.6), (7336.0, -1.6, 8.5)),
    ),
    "ru_bogdan": SileroVoiceProfile(
        highpass_hz=92.0,
        lowpass_hz=8400.0,
        notches=(
            (1400.0, -3.4, 3.0),
            (1820.0, -2.8, 1.8),
            (2620.0, -4.2, 2.6),
            (3560.0, -7.6, 3.6),
            (4810.0, -3.5, 3.2),
            (5824.0, -7.2, 6.0),
        ),
        shelf_freq_hz=6600.0,
        shelf_gain_db=-3.6,
        low_shelf_freq_hz=210.0,
        low_shelf_gain_db=1.0,
    ),
    "ru_eduard": SileroVoiceProfile(
        highpass_hz=86.0,
        lowpass_hz=12600.0,
        notches=((5789.0, -5.4, 8.0), (2250.0, -3.6, 3.2), (3844.0, -2.8, 5.3), (4500.0, -1.8, 6.2)),
    ),
    "ru_safarhuja": SileroVoiceProfile(
        highpass_hz=94.0,
        lowpass_hz=8000.0,
        notches=(
            (1850.0, -2.4, 1.8),
            (2620.0, -5.6, 3.6),
            (3590.0, -6.8, 4.2),
            (4550.0, -3.8, 3.8),
            (5836.0, -6.2, 6.0),
        ),
        shelf_freq_hz=6400.0,
        shelf_gain_db=-4.4,
        low_shelf_freq_hz=200.0,
        low_shelf_gain_db=0.8,
    ),
    "ru_kejilgan": SileroVoiceProfile(
        highpass_hz=108.0,
        lowpass_hz=12600.0,
        notches=((2918.0, -7.8, 4.4), (5801.0, -9.2, 7.8), (2320.0, -2.6, 4.2), (6516.0, -3.5, 8.0)),
    ),
    "ru_miyau": SileroVoiceProfile(
        highpass_hz=88.0,
        lowpass_hz=12600.0,
        notches=((5777.0, -5.4, 8.0), (9316.0, -1.6, 8.5)),
    ),
    "bel_anatoliy": SileroVoiceProfile(
        highpass_hz=88.0,
        lowpass_hz=9000.0,
        notches=(
            (1520.0, -2.6, 1.6),
            (2440.0, -4.4, 2.8),
            (3340.0, -5.5, 2.4),
            (4820.0, -6.0, 2.2),
            (5820.0, -7.4, 4.5),
        ),
        shelf_freq_hz=6600.0,
        shelf_gain_db=-2.6,
        low_shelf_freq_hz=210.0,
        low_shelf_gain_db=0.6,
    ),
    "ru_marat": SileroVoiceProfile(
        highpass_hz=84.0,
        lowpass_hz=9000.0,
        notches=(
            (1350.0, -4.4, 3.5),
            (2710.0, -8.0, 1.7),
            (4867.0, -3.6, 4.8),
            (5820.0, -3.8, 5.5),
            (6839.0, -5.2, 4.5),
        ),
        shelf_freq_hz=6600.0,
        shelf_gain_db=-2.4,
        low_shelf_freq_hz=230.0,
        low_shelf_gain_db=2.0,
    ),
    "ru_sibday": SileroVoiceProfile(
        highpass_hz=88.0,
        lowpass_hz=9200.0,
        notches=((1494.0, -6.0, 4.4), (2550.0, -3.2, 2.4), (3350.0, -5.4, 1.7), (5809.0, -4.2, 6.0)),
        shelf_freq_hz=6600.0,
        shelf_gain_db=-2.0,
        deess_amount=0.35,
        low_shelf_freq_hz=200.0,
        low_shelf_gain_db=-0.6,
    ),
    "ru_gamat": SileroVoiceProfile(
        highpass_hz=96.0,
        lowpass_hz=8200.0,
        notches=(
            (835.0, -4.2, 4.0),
            (1410.0, -5.6, 3.2),
            (2010.0, -2.6, 3.5),
            (3700.0, -3.4, 3.4),
            (5836.0, -4.2, 6.0),
        ),
        shelf_freq_hz=6400.0,
        shelf_gain_db=-4.8,
        low_shelf_freq_hz=200.0,
        low_shelf_gain_db=-1.4,
    ),
}

_DEFAULT_PROFILE = SileroVoiceProfile(
    highpass_hz=92.0,
    lowpass_hz=12200.0,
    notches=((5800.0, -4.0, 7.5),),
)


def _apply_dynamic_deesser(audio: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Фазово-когерентный нуль-фазовый де-эссер в полосе ~7 кГц без АМ-дребезга и гребенчатого звона."""
    amt = max(0.0, min(1.0, float(amount)))
    if amt <= 0.01 or sr < 16000 or sosfiltfilt is None or filtfilt is None or audio.size < 16:
        return audio

    x64 = audio.astype(np.float64, copy=False)
    padlen = min(128, max(0, x64.size - 2))

    # Нуль-фазовый полосовой фильтр: на резонансе 7 кГц сдвиг фазы относительно x64 равен ровно 0°,
    # поэтому вычитание x64 - sib * att не вносит гребенчатого окрашивания на согласных.
    sib = sosfiltfilt(_biquad_bandpass(7000.0, sr, q=0.85), x64, padlen=padlen)

    # Нуль-фазовое сглаживание огибающей с постоянной времени 16 мс полностью гасит пульсации на частоте F0 (100–250 Гц),
    # исключая амплитудную модуляцию (дребезжание) ВЧ-полосы, и не даёт задержки атаки.
    alpha = 1.0 - math.exp(-1.0 / max(1.0, sr * 0.016))
    env = filtfilt([alpha], [1.0, -(1.0 - alpha)], np.abs(sib), padlen=padlen)
    env = np.maximum(0.0, env)

    rms_speech = float(np.sqrt(np.mean(x64 * x64) + 1e-12))
    thr = max(1e-4, rms_speech * 0.085)

    # Ослабляем только избыточную энергию свистящих пиков, сохраняя естественную дикцию.
    excess = np.maximum(0.0, env - thr)
    att = np.minimum(0.75 * amt, (excess / (env + 1e-9)) * (0.95 * amt))
    return (x64 - sib * att).astype(np.float32, copy=False)


def apply_silero_voice_cleanup(audio: np.ndarray, sr: int, speaker: str) -> np.ndarray:
    """Применяет нуль-фазовую индивидуальную очистку от звона, дребезжания и сибилянтов для Silero v5."""
    x = to_mono_float32(audio)
    if x.size < 64 or sr <= 0:
        return x

    # 1. Снимаем микро-клиппинг вокодера (> 1.0) до фильтрации.
    x = soft_true_peak_limit(x, ceiling_dbfs=-1.0)
    prof = SILERO_VOICE_PROFILES.get(speaker or "", _DEFAULT_PROFILE)

    if sosfiltfilt is not None and sosfilt is not None:
        sections: list[np.ndarray] = []
        # В нуль-фазовом sosfiltfilt сигнал проходит через каждый биквад дважды (вперёд и назад),
        # поэтому для HPF/LPF берётся ровно одна секция 2-го порядка (в сумме LR4, -24 дБ/окт, 0.0 мс ГЗ),
        # а для peaking и шельфов передаётся ровно половина целевого усиления в дБ (gain_db * 0.5).
        if prof.highpass_hz >= 30.0:
            sections.append(_biquad_highpass(prof.highpass_hz, sr, q=0.7071))
        if abs(prof.low_shelf_gain_db) >= 0.1 and 40.0 <= prof.low_shelf_freq_hz < sr * 0.45:
            sections.append(_biquad_lowshelf(prof.low_shelf_freq_hz, prof.low_shelf_gain_db * 0.5, sr, slope=0.85))
        for freq_hz, gain_db, q in prof.notches:
            if abs(gain_db) >= 0.1 and 100.0 <= freq_hz < sr * 0.45:
                sections.append(_biquad_peaking(freq_hz, gain_db * 0.5, sr, q=q))
        if abs(prof.shelf_gain_db) >= 0.1 and prof.shelf_freq_hz < sr * 0.45:
            sections.append(_biquad_highshelf(prof.shelf_freq_hz, prof.shelf_gain_db * 0.5, sr, slope=0.85))
        if prof.lowpass_hz < sr * 0.44:
            sections.append(_biquad_lowpass(prof.lowpass_hz, sr, q=0.7071))

        if sections:
            sos = np.vstack(sections)
            x64 = x.astype(np.float64)
            if x64.size >= 16:
                padlen = min(128, max(0, x64.size - 2))
                x = sosfiltfilt(sos, x64, padlen=padlen).astype(np.float32)
            else:
                # Безопасный откат для сверхкоротких фрагментов (< 16 отсчётов).
                x = sosfilt(sos, x64).astype(np.float32)

    # 2. Деликатное фазово-когерентное усмирение свистящих «с/щ/ц», если задано профилем.
    if prof.deess_amount > 0.01:
        x = _apply_dynamic_deesser(x, sr, prof.deess_amount)

    # 3. Финальный True Peak limiter (-1.0 dBFS).
    return soft_true_peak_limit(x, ceiling_dbfs=-1.0)
