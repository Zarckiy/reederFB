"""Акустический профилировщик манеры чтения диктора по эталонной аудиозаписи (Вариант 1).

Извлекает из аудиозаписи живого диктора (.wav, .mp3, .ogg, .flac, .m4a):
1. Ритм и паузы (короткие/средние/длинные/абзацные паузы в мс + темп речи в слогах/сек).
2. Интонационный профиль F0 (медианная высота, подбор ближайшего диктора Silero v5,
   размах интонации для «!» и «?», а также 5-точечный контур повествовательной фразы).
3. Спектральный баланс (LTAS по 4 полосам RBJ-эквалайзера + плотность компрессии).

Результат сохраняется как лёгкий JSON-профиль в data/voice_styles/ и применяется
одинаково на Windows (FastAPI + Silero v5) и Android (VoiceDspProcessor.java).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .config import VOICE_STYLES_DIR, ensure_directories

# Опорные медианные частоты (Гц) базовых голосов Silero v5 (для автоматического подбора диктора).
_SILERO_VOICE_F0_REF: list[tuple[str, str, float]] = [
    ("ru_eduard", "male", 96.0),
    ("ru_safarhuja", "male", 105.0),
    ("ru_kejilgan", "male", 110.0),
    ("ru_miyau", "male", 111.0),
    ("ru_dmitriy", "male", 114.0),
    ("ru_igor", "male", 122.0),
    ("ru_alexandr", "male", 126.0),
    ("ru_bogdan", "male", 130.0),
    ("bel_anatoliy", "male", 130.0),
    ("ru_roman", "male", 136.0),
    ("ru_marat", "male", 138.0),
    ("ru_sibday", "male", 152.0),
    ("ru_gamat", "male", 160.0),
    ("ru_zara", "female", 174.0),
    ("ru_zinaida", "female", 184.0),
    ("ru_alfia", "female", 194.0),
    ("ru_oksana", "female", 200.0),
    ("ru_ekaterina", "female", 208.0),
    ("ru_ramilia", "female", 214.0),
    ("ru_vika", "female", 224.0),
    ("ru_karina", "female", 234.0),
]

# Опорные относительные уровни полос спектра (дБ относительно Mid 300-1200 Гц) нейтрального Silero v5.
_SILERO_NEUTRAL_BAND_REL_DB = {
    "low": -2.5,       # 80..300 Гц
    "mid": 0.0,        # 300..1200 Гц (опорная полоса)
    "presence": -11.5, # 1800..4500 Гц
    "air": -23.0,      # 6000..11000 Гц
}

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _round_step(val: float, step: float, lo: float, hi: float) -> float:
    """Округляет значение с заданным шагом и ограничивает диапазоном [lo, hi]."""
    clamped = max(lo, min(hi, float(val)))
    return round(round(clamped / step) * step, 4)


def _round_int_step(val: float, step: int, lo: int, hi: int) -> int:
    """Округляет целое значение к кратному step в пределах [lo, hi]."""
    clamped = max(lo, min(hi, int(round(val))))
    return int(round(clamped / step) * step)


def _load_audio_mono_24k(audio_bytes: bytes, filename: str) -> tuple[np.ndarray, int, float]:
    """Декодирует аудиофайл (.wav/.mp3/.ogg/.flac/.m4a) в моно float32 24 кГц.

    Ограничивает длительность анализа первыми 120 секундами для быстрого отклика.
    """
    if not audio_bytes:
        raise ValueError("Загруженный аудиофайл пуст.")

    target_sr = 24000
    max_sec = 120.0
    ext = Path(filename or "sample.wav").suffix.lower() or ".wav"

    y: np.ndarray | None = None
    orig_sr = target_sr

    # 1. Быстрый путь через soundfile (WAV, FLAC, OGG).
    try:
        import soundfile as sf

        with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
            orig_sr = int(f.samplerate)
            max_frames = int(orig_sr * max_sec)
            data = f.read(frames=max_frames, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        y = np.asarray(data, dtype=np.float32)
    except Exception:
        y = None

    # 2. Резервный путь через librosa (MP3, M4A, AAC, WebM и др.) с временным файлом.
    if y is None:
        import librosa

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            y_loaded, sr_loaded = librosa.load(tmp_path, sr=target_sr, mono=True, duration=max_sec)
            y = np.asarray(y_loaded, dtype=np.float32)
            orig_sr = int(sr_loaded)
        except Exception as exc:
            raise ValueError(
                f"Не удалось декодировать аудиофайл ({ext}). "
                f"Используйте WAV, MP3, OGG или FLAC. Детали: {exc}"
            ) from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    if y is None or y.size == 0:
        raise ValueError("Аудиофайл не содержит звуковых данных.")

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    duration_sec = float(y.size) / float(max(1, orig_sr))

    if orig_sr != target_sr:
        import librosa

        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32, copy=False)

    # Нормализуем пиковую амплитуду для стабильного VAD и анализа спектра.
    peak = float(np.max(np.abs(y)))
    if peak < 1e-4:
        raise ValueError("В записи обнаружена только тишина.")
    y = (y / peak * 0.95).astype(np.float32, copy=False)
    return y, target_sr, duration_sec


def _extract_speech_intervals(y: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """Находит интервалы активной речи (сэмплы) и отфильтровывает случайные щелчки < 120 мс."""
    import librosa

    raw_intervals = librosa.effects.split(y, top_db=28, frame_length=1024, hop_length=256)
    min_speech_samples = int(sr * 0.12)
    min_gap_merge = int(sr * 0.085)

    merged: list[tuple[int, int]] = []
    for s, e in raw_intervals:
        si, ei = int(s), int(e)
        if ei - si < min_speech_samples:
            continue
        if merged and si - merged[-1][1] < min_gap_merge:
            merged[-1] = (merged[-1][0], ei)
        else:
            merged.append((si, ei))
    return merged


def _analyze_pauses_and_tempo(
    y: np.ndarray,
    sr: int,
    intervals: list[tuple[int, int]],
) -> dict[str, Any]:
    """Оценивает характерные длины пауз (мс) и темп артикуляции (слогов/сек)."""
    import librosa

    gaps_ms: list[float] = []
    for i in range(1, len(intervals)):
        gap_s = (intervals[i][0] - intervals[i - 1][1]) / float(sr)
        gap_ms = gap_s * 1000.0
        if 90.0 <= gap_ms <= 2400.0:
            gaps_ms.append(gap_ms)

    if len(gaps_ms) >= 4:
        arr = np.array(gaps_ms, dtype=np.float64)
        p25 = float(np.percentile(arr, 25))
        p50 = float(np.percentile(arr, 50))
        p75 = float(np.percentile(arr, 75))
        p90 = float(np.percentile(arr, 90))

        comma_ms = _round_int_step(p25 * 0.90, 20, 100, 420)
        semicolon_ms = _round_int_step(p50 * 0.92, 20, 140, 520)
        dash_ms = _round_int_step(max(p50 * 1.15, comma_ms + 80), 20, 200, 680)
        period_ms = _round_int_step(max(p75 * 0.85, comma_ms + 60), 20, 180, 760)
        excl_ms = _round_int_step(max(period_ms + 40, p75 * 0.95), 20, 220, 820)
        para_ms = _round_int_step(max(p90 * 0.95, period_ms + 80), 50, 250, 1100)
    elif len(gaps_ms) >= 1:
        med = float(np.median(gaps_ms))
        comma_ms = _round_int_step(med * 0.55, 20, 120, 360)
        semicolon_ms = _round_int_step(med * 0.65, 20, 160, 420)
        dash_ms = _round_int_step(med * 0.90, 20, 220, 560)
        period_ms = _round_int_step(med * 0.80, 20, 200, 560)
        excl_ms = _round_int_step(med * 0.95, 20, 240, 620)
        para_ms = _round_int_step(med * 1.15, 50, 300, 900)
    else:
        comma_ms, semicolon_ms, dash_ms = 220, 240, 360
        period_ms, excl_ms, para_ms = 280, 360, 400

    # Оцениваем темп речи (слогов/сек) по пикам полосовой речевой огибающей (250–3200 Гц, метод de Jong–Wempe).
    active_parts = [y[s:e] for s, e in intervals]
    active_y = np.concatenate(active_parts) if active_parts else y
    active_sec = max(0.5, float(active_y.size) / float(sr))

    from scipy.signal import butter, find_peaks, sosfiltfilt

    sos_bp = butter(2, [250.0 / (sr * 0.5), 3200.0 / (sr * 0.5)], btype="bandpass", output="sos")
    try:
        speech_band = sosfiltfilt(sos_bp, active_y.astype(np.float64))
    except ValueError:
        speech_band = active_y.astype(np.float64)

    env_hop = max(64, int(round(sr * 0.010)))  # шаг 10 мс (100 Гц)
    env_win = env_hop * 3                     # окно 30 мс
    n_frames = max(0, (speech_band.size - env_win) // env_hop)
    if n_frames > 10:
        sq = speech_band ** 2
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        starts = np.arange(n_frames) * env_hop
        rms_env = np.sqrt(np.maximum(0.0, (csum[starts + env_win] - csum[starts]) / float(env_win)))
        # Лёгкое сглаживание (окно 50 мс) для подавления микро-дребезга согласных.
        kernel = np.hanning(5)
        kernel /= np.sum(kernel)
        smooth_env = np.convolve(rms_env, kernel, mode="same")
        med_lvl = float(np.median(smooth_env))
        p90_lvl = float(np.percentile(smooth_env, 90))
        min_prom = max(1e-4, (p90_lvl - med_lvl) * 0.22)
        min_height = max(1e-4, med_lvl * 0.55)
        peaks, _ = find_peaks(
            smooth_env,
            distance=11,  # минимум 110 мс между слогами (до ~9 слог/с)
            prominence=min_prom,
            height=min_height,
        )
        syllables_per_sec = float(peaks.size) / active_sec
    else:
        syllables_per_sec = 4.5

    if syllables_per_sec < 3.4:
        silero_rate = "slow"
    elif syllables_per_sec < 4.15:
        silero_rate = "90%"
    elif syllables_per_sec < 5.15:
        silero_rate = "medium"
    elif syllables_per_sec < 5.95:
        silero_rate = "110%"
    else:
        silero_rate = "fast"

    return {
        "comma_pause_ms": comma_ms,
        "semicolon_pause_ms": semicolon_ms,
        "dash_pause_ms": dash_ms,
        "period_pause_ms": period_ms,
        "exclamation_pause_ms": excl_ms,
        "paragraph_pause_ms": para_ms,
        "silero_rate": silero_rate,
        "syllables_per_sec": round(syllables_per_sec, 2),
        "pauses_detected": len(gaps_ms),
        "active_speech_sec": round(active_sec, 2),
    }


def _analyze_pitch_and_contours(
    y: np.ndarray,
    sr: int,
    intervals: list[tuple[int, int]],
) -> dict[str, Any]:
    """Извлекает F0 диктора, подбирает базовый голос Silero, выразительность и 5-точечный контур фразы."""
    import librosa

    # Для скорости берём до 45 секунд активной речи с сохранением границ фраз.
    selected: list[np.ndarray] = []
    phrase_slices: list[tuple[int, int]] = []
    acc_samples = 0
    max_samples = int(sr * 45.0)
    for s, e in intervals:
        seg = y[s:e]
        if seg.size < int(sr * 0.25):
            continue
        if acc_samples + seg.size > max_samples and selected:
            break
        start_pos = acc_samples
        selected.append(seg)
        acc_samples += seg.size
        phrase_slices.append((start_pos, acc_samples))

    if not selected:
        selected = [y[:max_samples]]
        phrase_slices = [(0, selected[0].size)]

    joined = np.concatenate(selected)
    hop = 256
    f0, _, _ = librosa.pyin(
        joined,
        fmin=65.0,
        fmax=420.0,
        sr=sr,
        frame_length=2048,
        hop_length=hop,
    )
    valid = f0[np.isfinite(f0) & (f0 >= 65.0) & (f0 <= 420.0)]

    if valid.size < 15:
        return {
            "gender": "female",
            "median_f0_hz": 205.0,
            "pitch_range_st": 5.5,
            "recommended_speaker": "ru_ekaterina",
            "eq_pitch_semitones": 0.0,
            "intonation_excl_amount": 60,
            "intonation_quest_amount": 60,
            "narrative_contour_st": [0.0, 0.0, 0.0, 0.0, 0.0],
        }

    median_f0 = float(np.median(valid))
    p10 = float(np.percentile(valid, 10))
    p90 = float(np.percentile(valid, 90))
    pitch_range_st = max(1.0, 12.0 * math.log2(max(p90, 1.0) / max(p10, 1.0)))

    gender = "male" if median_f0 < 158.0 else "female"

    # Подбираем ближайший по регистру голос Silero v5 того же пола.
    pool = [item for item in _SILERO_VOICE_F0_REF if item[1] == gender]
    best_spk, _, best_ref_f0 = min(pool, key=lambda item: abs(math.log2(median_f0 / item[2])))

    # Безопасная подстройка высоты в узком коридоре [-1.0, +0.5] пт,
    # чтобы исключить искажение формант («визг / бурундук») на голосах Silero.
    raw_shift_st = 12.0 * math.log2(median_f0 / best_ref_f0)
    pitch_shift_st = _round_step(raw_shift_st * 0.45, 0.5, -1.0, 0.5)

    # Маппинг размаха интонации на комфортный книжный диапазон выразительности ! и ? (30..75%).
    norm_expr = max(0.0, min(1.0, (pitch_range_st - 3.2) / 6.8))
    excl_amount = _round_int_step(30.0 + norm_expr * 45.0, 5, 30, 75)
    quest_amount = _round_int_step(35.0 + norm_expr * 40.0, 5, 35, 75)

    # Повествовательный WSOLA-контур оставляем нулевым по умолчанию: перенос питч-контура
    # на каждую фразу через WSOLA без сохранения формант даёт «визг». Из записи диктора
    # безопасно переносятся ритм, паузы, темп, глубина !/? и мягкий спектральный EQ.
    narrative_contour = [0.0, 0.0, 0.0, 0.0, 0.0]

    return {
        "gender": gender,
        "median_f0_hz": round(median_f0, 1),
        "pitch_range_st": round(pitch_range_st, 2),
        "recommended_speaker": best_spk,
        "eq_pitch_semitones": pitch_shift_st,
        "intonation_excl_amount": excl_amount,
        "intonation_quest_amount": quest_amount,
        "narrative_contour_st": narrative_contour,
    }


def _analyze_spectral_eq(
    y: np.ndarray,
    sr: int,
    intervals: list[tuple[int, int]],
    gender: str,
) -> dict[str, Any]:
    """Сравнивает долгосрочный спектр (LTAS) диктора с эталоном Silero и рассчитывает 4 полосы EQ."""
    import librosa

    active_parts = [y[s:e] for s, e in intervals]
    active_y = np.concatenate(active_parts) if active_parts else y
    active_y = active_y[: int(sr * 60.0)]

    n_fft = 2048
    stft_mag = np.abs(librosa.stft(active_y, n_fft=n_fft, hop_length=512))
    power = np.mean(stft_mag ** 2, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    def band_db(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            return -60.0
        val = float(np.mean(power[mask]))
        return 10.0 * math.log10(max(val, 1e-12))

    low_raw = band_db(80.0, 300.0)
    mid_raw = band_db(300.0, 1200.0)
    pres_raw = band_db(1800.0, 4500.0)
    air_raw = band_db(6000.0, 11000.0)

    rel_low = low_raw - mid_raw
    rel_pres = pres_raw - mid_raw
    rel_air = air_raw - mid_raw

    # Дельта относительно нейтрального спектра Silero, с мягким коэффициентом 0.45 (без перегибов EQ).
    low_db = _round_step((rel_low - _SILERO_NEUTRAL_BAND_REL_DB["low"]) * 0.45, 0.5, -4.0, 5.5)
    presence_db = _round_step((rel_pres - _SILERO_NEUTRAL_BAND_REL_DB["presence"]) * 0.40, 0.5, -3.5, 4.5)
    air_db = _round_step((rel_air - _SILERO_NEUTRAL_BAND_REL_DB["air"]) * 0.35, 0.5, -4.0, 3.5)
    # Если голос плотный и тёплый, слегка прибираем коробочность 500 Гц для студийной чистоты.
    mid_db = _round_step(-1.0 if low_db >= 1.5 else -0.5, 0.5, -3.5, 2.0)

    # Оцениваем плотность (компрессию) по разнице P90 и P25 RMS на активной речи.
    rms = librosa.feature.rms(y=active_y, frame_length=1024, hop_length=512)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    active_rms = rms_db[rms_db > float(np.percentile(rms_db, 20))]
    dyn_range = (
        float(np.percentile(active_rms, 90) - np.percentile(active_rms, 25))
        if active_rms.size >= 10
        else 14.0
    )
    # Чем меньше динамический диапазон (плотнее студийная речь диктора), тем выше компрессия.
    comp_raw = 55.0 - max(0.0, min(18.0, dyn_range - 6.0)) * 2.2
    compression = _round_int_step(comp_raw, 5, 15, 60)

    highpass_hz = 65 if gender == "male" else 85

    return {
        "eq_enabled": True,
        "eq_highpass_hz": highpass_hz,
        "eq_low_db": low_db,
        "eq_mid_db": mid_db,
        "eq_presence_db": presence_db,
        "eq_air_db": air_db,
        "eq_compression": compression,
        "eq_robot_amount": 0,
    }


def analyze_voice_sample(
    audio_bytes: bytes,
    filename: str,
    style_name: str = "",
) -> dict[str, Any]:
    """Выполняет полный акустический анализ записи диктора и формирует готовый профиль."""
    y, sr, duration_sec = _load_audio_mono_24k(audio_bytes, filename)
    intervals = _extract_speech_intervals(y, sr)

    active_total_sec = sum((e - s) for s, e in intervals) / float(sr)
    if active_total_sec < 2.0:
        raise ValueError(
            "Слишком короткий фрагмент речи (менее 2 секунд). Загрузите запись диктора длительностью 15–120 секунд."
        )

    pauses_info = _analyze_pauses_and_tempo(y, sr, intervals)
    pitch_info = _analyze_pitch_and_contours(y, sr, intervals)
    eq_info = _analyze_spectral_eq(y, sr, intervals, pitch_info["gender"])

    clean_name = (style_name or "").strip()
    if not clean_name:
        stem = Path(filename or "Диктор").stem.strip()
        clean_name = f"Стиль: {stem[:36]}" if stem else "Профиль диктора"

    style_id = f"style_{uuid.uuid4().hex[:10]}"
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    profile: dict[str, Any] = {
        "id": style_id,
        "name": clean_name,
        "source_filename": Path(filename or "sample.wav").name,
        "duration_sec": round(duration_sec, 1),
        "created_at": now_iso,
        "metrics": {
            "gender": pitch_info["gender"],
            "median_f0_hz": pitch_info["median_f0_hz"],
            "pitch_range_st": pitch_info["pitch_range_st"],
            "syllables_per_sec": pauses_info["syllables_per_sec"],
            "pauses_detected": pauses_info["pauses_detected"],
            "active_speech_sec": pauses_info["active_speech_sec"],
        },
        "settings": {
            "speaker": pitch_info["recommended_speaker"],
            "silero_rate": pauses_info["silero_rate"],
            "period_pause_ms": pauses_info["period_pause_ms"],
            "comma_pause_ms": pauses_info["comma_pause_ms"],
            "dash_pause_ms": pauses_info["dash_pause_ms"],
            "exclamation_pause_ms": pauses_info["exclamation_pause_ms"],
            "semicolon_pause_ms": pauses_info["semicolon_pause_ms"],
            "paragraph_pause_ms": pauses_info["paragraph_pause_ms"],
            "intonation_excl_amount": pitch_info["intonation_excl_amount"],
            "intonation_quest_amount": pitch_info["intonation_quest_amount"],
            "narrative_contour_st": pitch_info["narrative_contour_st"],
            "eq_enabled": eq_info["eq_enabled"],
            "eq_preset": f"voice_style:{style_id}",
            "eq_highpass_hz": eq_info["eq_highpass_hz"],
            "eq_low_db": eq_info["eq_low_db"],
            "eq_mid_db": eq_info["eq_mid_db"],
            "eq_presence_db": eq_info["eq_presence_db"],
            "eq_air_db": eq_info["eq_air_db"],
            "eq_compression": eq_info["eq_compression"],
            "eq_pitch_semitones": pitch_info["eq_pitch_semitones"],
            "eq_robot_amount": 0,
        },
    }
    return profile


def _style_path(style_id: str) -> Path:
    safe = _SAFE_ID_RE.sub("", style_id or "")
    if not safe:
        raise ValueError("Некорректный идентификатор стиля.")
    return VOICE_STYLES_DIR / f"{safe}.json"


def save_voice_style(profile: dict[str, Any]) -> dict[str, Any]:
    """Сохраняет JSON-профиль диктора в data/voice_styles/."""
    ensure_directories()
    path = _style_path(str(profile.get("id", "")))
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return profile


def list_voice_styles() -> list[dict[str, Any]]:
    """Возвращает список всех сохранённых профилей дикторов (новые сверху)."""
    ensure_directories()
    items: list[dict[str, Any]] = []
    for p in VOICE_STYLES_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("id"):
                items.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    items.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
    return items


def delete_voice_style(style_id: str) -> bool:
    """Удаляет профиль диктора по ID."""
    ensure_directories()
    try:
        path = _style_path(style_id)
    except ValueError:
        return False
    if path.exists():
        path.unlink()
        return True
    return False
