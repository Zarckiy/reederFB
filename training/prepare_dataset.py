"""Универсальный конвейер подготовки датасета для обучения ONNX VITS напрямую на ru_ipa_g2p.py.

Поддерживает два режима входа:
1. `--ljspeech <папка>` — готовая папка `wavs/ + metadata.csv` (например, выход `fetch_cc0_speaker.py`).
2. `--raw-audio <папка_или_файл>` — длинные сырые записи диктора (WAV/FLAC/MP3/M4A/OGG):
   нарезка по паузам (VAD с защитой краёв 80 мс) + авторасшифровка через `faster-whisper` (MIT).

Ключевые особенности:
- Параметризация `--sample-rate` (`22050` для быстрого fine-tune от CC0-чекпоинта; `44100`/`48000`
  как готовая заготовка под обучение с нуля в студийном качестве).
- 100% отказ от `espeak-ng`: расстановка ударений через `backend/text_processor.py` (`silero-stress` +
  `ru_stress_dict.tsv` + `ru_surnames.tsv`) и кодирование фонем через наш `backend/ru_ipa_g2p.py`.
- Формирует `dataset.jsonl` + `config.json` (с `phoneme_id_map`, полностью совместимой с reederFB).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, istft, resample_poly, sosfilt, stft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ru_ipa_g2p import russian_text_to_ipa, text_to_piper_ids
from backend.text_processor import apply_russian_stress

# Базовый phoneme_id_map берём из установленного CC0-конфига модели (или встроенной таблицы Piper).
DEFAULT_PIPER_CONFIG_CANDIDATES = [
    PROJECT_ROOT / "training" / "checkpoints" / "ru_RU-dmitri-medium.config.json",
    PROJECT_ROOT / "models" / "onnx_voices" / "ru_RU-dmitri-medium" / "model.onnx.json",
    PROJECT_ROOT / "models" / "onnx_voices" / "ru_RU-denis-medium" / "model.onnx.json",
]

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}


def _load_base_phoneme_id_map() -> dict[str, list[int]]:
    """Загружает каноническую таблицу phoneme_id_map формата Piper (256 символов)."""
    for p in DEFAULT_PIPER_CONFIG_CANDIDATES:
        if p.is_file():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            pmap = cfg.get("phoneme_id_map")
            if isinstance(pmap, dict) and len(pmap) >= 50:
                return pmap
    raise FileNotFoundError(
        "Не найден базовый config.json с phoneme_id_map. Скачайте хотя бы один CC0-голос "
        "(dmitri/denis) или базовый чекпоинт в training/checkpoints/."
    )


def _get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    import shutil

    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    raise RuntimeError("Не найден ffmpeg. Установите imageio-ffmpeg.")


def _load_audio_mono(path: Path, target_sr: int) -> np.ndarray:
    """Читает аудиофайл любого поддерживаемого формата в моно float32 целевой частоты."""
    ext = path.suffix.lower()
    if ext in (".wav", ".flac", ".ogg"):
        try:
            import soundfile as sf

            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1, dtype=np.float32)
            if sr != target_sr and data.size > 0:
                g = math.gcd(int(sr), int(target_sr))
                data = resample_poly(data.astype(np.float64), target_sr // g, sr // g).astype(np.float32)
            return data.astype(np.float32, copy=False)
        except Exception:
            pass

    ffmpeg_exe = _get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def estimate_snr_db(wav: np.ndarray, sr: int) -> float:
    """Оценивает отношение сигнал/шум (SNR, дБ) по 20-мс фреймам сигнала.

    Использует 90-й перцентиль RMS как уровень активной речи и 10-й перцентиль
    как оценку фонового шума, ограничивая результат диапазоном [0.0, 60.0] дБ.
    """
    hop = max(1, int(sr * 0.020))
    n_frames = wav.size // hop
    if n_frames < 5:
        return 0.0
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_rms = float(np.percentile(rms, 90))
    nonzero = rms[rms > 1e-7]
    if nonzero.size > 0:
        # Берём медиану нижних 10% ненулевых фреймов, чтобы случайная цифровая тишина не завышала SNR.
        k = max(1, int(math.ceil(nonzero.size * 0.10)))
        noise_rms = float(np.median(np.sort(nonzero)[:k]))
    else:
        noise_rms = float(np.percentile(rms, 10))
    noise_rms = max(noise_rms, 1e-6)
    snr = 20.0 * math.log10((speech_rms + 1e-8) / (noise_rms + 1e-8))
    return float(max(0.0, min(60.0, snr)))


def denoise_spectral_wiener(wav: np.ndarray, sr: int, strength: float = 0.72) -> np.ndarray:
    """Выполняет мягкое спектральное шумоподавление (фильтр Винера в STFT) на базе SciPy (BSD-3-Clause).

    Оценивает профиль стационарного фонового шума по самым тихим фреймам и 5-му перцентилю спектра,
    затем сглаживает коэффициент усиления по времени и частоте для устранения «музыкальных» артефактов.
    """
    if strength <= 0.0 or wav.size < int(sr * 0.25):
        return wav.astype(np.float32, copy=False)

    nperseg = 1024 if sr <= 24000 else 2048
    noverlap = (nperseg * 3) // 4
    _, _, zxx = stft(wav.astype(np.float64), fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    mag2 = (zxx.real * zxx.real) + (zxx.imag * zxx.imag)
    num_freqs, num_frames = mag2.shape
    if num_frames < 6 or num_freqs < 4:
        return wav.astype(np.float32, copy=False)

    # Оцениваем профиль шума по медиане самых тихих фреймов (нижние 12% по общей энергии),
    # не используя поэлементный 5-й перцентиль (он для случайного шума занижен в ~10 раз из-за экспоненциального распределения |STFT|^2).
    # Чтобы не задеть тихую речь на клипах без пауз, ограничиваем noise_psd сверху долей от средней энергии активных фреймов.
    frame_e = np.mean(mag2, axis=0)
    k = max(4, min(num_frames // 5, int(num_frames * 0.12)))
    quiet_idx = np.argsort(frame_e)[:k]
    noise_quiet = np.median(mag2[:, quiet_idx], axis=1, keepdims=True)
    # Если самый тихий участок почти равен по энергии медиане речи (клип без пауз), ослабляем оценку.
    med_frame_e = float(np.median(frame_e)) + 1e-12
    quiet_frame_e = float(np.median(frame_e[quiet_idx]))
    if quiet_frame_e > med_frame_e * 0.25:
        noise_psd = noise_quiet * 0.45
    else:
        noise_psd = noise_quiet * 1.45

    post_snr = mag2 / (noise_psd + 1e-12)
    wiener = np.clip((post_snr - 1.0) / (post_snr + 1e-6), 0.0, 1.0)

    # Двумерное сглаживание маски (3x3) по времени и частоте подавляет «булькающие» пики.
    padded_t = np.pad(wiener, ((0, 0), (1, 1)), mode="edge")
    wiener_t = (padded_t[:, :-2] + padded_t[:, 1:-1] + padded_t[:, 2:]) / 3.0
    padded_f = np.pad(wiener_t, ((1, 1), (0, 0)), mode="edge")
    wiener_smooth = (padded_f[:-2, :] + padded_f[1:-1, :] + padded_f[2:, :]) / 3.0

    # Сохраняем мягкий минимальный порог (-20 дБ), чтобы дыхание и тихие фрикативы звучали естественно.
    gain_floor = 0.10
    gain = np.maximum(gain_floor, 1.0 - float(strength) * (1.0 - wiener_smooth))

    _, out = istft(zxx * gain, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    if out.size > wav.size:
        out = out[: wav.size]
    elif out.size < wav.size:
        out = np.pad(out, (0, wav.size - out.size))
    if not np.all(np.isfinite(out)):
        return wav.astype(np.float32, copy=False)
    return out.astype(np.float32)


def _clean_and_normalize_clip(
    wav: np.ndarray,
    sr: int,
    *,
    denoise_mode: str = "spectral",
    denoise_strength: float = 0.72,
) -> tuple[np.ndarray, float, float]:
    """Очищает клип от саб-баса (<75 Гц), подавляет стационарный шум, обрезает края и нормализует RMS.

    Возвращает кортеж (очищенный_сигнал, snr_до_очистки_дБ, snr_после_очистки_дБ).
    """
    if wav.size < int(sr * 0.5):
        return np.zeros(0, dtype=np.float32), 0.0, 0.0

    # Убираем постоянное смещение и низкочастотный гул/ветер ниже 75 Гц.
    wav = wav - float(np.mean(wav))
    sos = butter(2, 75.0, btype="highpass", fs=sr, output="sos")
    wav = sosfilt(sos, wav.astype(np.float64)).astype(np.float32)

    snr_before = estimate_snr_db(wav, sr)
    if denoise_mode == "spectral":
        wav = denoise_spectral_wiener(wav, sr, strength=denoise_strength)
    snr_after = estimate_snr_db(wav, sr)

    # Щадящая обрезка краевой тишины: порог 0.002 и запас 80 мс с обеих сторон,
    # чтобы гарантированно сохранить начальные «с/ф/х/щ» и конечные смычки.
    keep = int(sr * 0.080)
    ns = np.flatnonzero(np.abs(wav) >= 0.002)
    if ns.size == 0:
        return np.zeros(0, dtype=np.float32), snr_before, snr_after
    start = max(0, int(ns[0]) - keep)
    end = min(wav.size, int(ns[-1]) + keep + 1)
    wav = wav[start:end].copy()

    # Короткий 5 мс фейд на самых краях (внутри 80 мс буфера тишины).
    fade = min(int(sr * 0.005), wav.size // 8)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wav[:fade] *= ramp
        wav[-fade:] *= ramp[::-1]

    # Нормализация активной громкости к -20 dBFS (RMS ~0.10) с безопасным лимитером -1 dBFS (0.89).
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 1e-4:
        return np.zeros(0, dtype=np.float32), snr_before, snr_after
    target_rms = 0.10
    gain = min(6.0, target_rms / rms)
    wav = (wav * gain).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 0.89:
        wav = (wav * (0.89 / peak)).astype(np.float32)
    return wav, snr_before, snr_after


def _save_wav16(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _extract_voice_profile(wav: np.ndarray, sr: int) -> dict[str, Any] | None:
    """Извлекает компактный акустический профиль клипа для кластерного фильтра однородности голоса.

    Вычисляет:
    - f0_st: медианный основной тон в полутонах относительно 100 Гц (ловит крики, шёпот и пародийный бас);
    - f0_span_st: разброс тона p90-p10 внутри клипа в полутонах (ловит театральные перепады);
    - centroid_hz: медианный спектральный центроид активных фреймов (ловит смену микрофона и гнусавость);
    - spec_vec: L2-нормированный 20-полосный лог-спектр тембра (ловит смену акустики/микрофона).
    """
    frame_len = max(128, int(sr * 0.040))
    hop = max(64, int(sr * 0.020))
    if wav.size < frame_len * 4:
        return None

    rms_all = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms_all < 1e-4:
        return None

    win = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / float(sr))
    # 20 логарифмически распределённых полос от 100 Гц до min(7500 Гц, 0.45 * sr)
    band_edges = np.geomspace(100.0, min(7500.0, float(sr) * 0.45), 21)
    band_masks = [(freqs >= band_edges[i]) & (freqs < band_edges[i + 1]) for i in range(20)]

    lo_lag = max(2, int(sr / 320.0))
    hi_lag = min(frame_len - 2, int(sr / 60.0))

    f0_vals: list[float] = []
    centroids: list[float] = []
    band_accum = np.zeros(20, dtype=np.float64)
    active_cnt = 0

    for pos in range(0, wav.size - frame_len, hop):
        fr = wav[pos : pos + frame_len]
        fr_rms = float(np.sqrt(np.mean(fr * fr) + 1e-12))
        if fr_rms < rms_all * 0.35:
            continue
        wfr = fr * win
        spec = np.abs(np.fft.rfft(wfr)) + 1e-8
        spec_sum = float(np.sum(spec))
        centroids.append(float(np.sum(freqs * spec) / spec_sum))

        power = spec * spec
        for b_idx, b_mask in enumerate(band_masks):
            if np.any(b_mask):
                band_accum[b_idx] += float(np.mean(power[b_mask]))
        active_cnt += 1

        # Оценка F0 через нормированную автокорреляцию на звонких фреймах.
        ac = np.correlate(wfr, wfr, mode="full")[frame_len - 1 :]
        if ac[0] > 1e-8 and hi_lag > lo_lag:
            pk = lo_lag + int(np.argmax(ac[lo_lag:hi_lag]))
            if float(ac[pk] / ac[0]) > 0.38:
                f0_vals.append(float(sr) / float(pk))

    if active_cnt < 5 or len(f0_vals) < 4:
        return None

    f0_arr = np.array(f0_vals, dtype=np.float64)
    f0_st_arr = 12.0 * np.log2(np.clip(f0_arr, 50.0, 400.0) / 100.0)
    f0_med_st = float(np.median(f0_st_arr))
    f0_span_st = float(np.percentile(f0_st_arr, 90) - np.percentile(f0_st_arr, 10))
    centroid_hz = float(np.median(centroids))

    log_bands = np.log1p(band_accum / max(1, active_cnt) * 1e4)
    log_bands = log_bands - float(np.mean(log_bands))
    norm = float(np.linalg.norm(log_bands)) + 1e-8
    spec_vec = (log_bands / norm).astype(np.float32)

    return {
        "f0_med_hz": float(np.median(f0_arr)),
        "f0_st": f0_med_st,
        "f0_span_st": f0_span_st,
        "centroid_hz": centroid_hz,
        "spec_vec": spec_vec,
    }


def _filter_voice_consistency(
    candidates: list[dict[str, Any]],
    max_f0_dev_st: float = 3.2,
    max_f0_span_st: float = 10.5,
    max_centroid_oct: float = 0.40,
    min_timbre_cos: float = 0.86,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Оставляет только акустически однородное ядро записей диктора.

    Автоматически отсеивает театральные крики, шёпот, пародийный бас, резкую смену микрофона
    и клипы с нетипичной окраской, чтобы VITS не усреднял противоречивые тембры в хрипоту.
    """
    if len(candidates) < 20:
        return candidates, {"applied": False, "reason": "мало клипов (<20)"}

    f0_sts = np.array([c["profile"]["f0_st"] for c in candidates], dtype=np.float64)
    cents = np.array([c["profile"]["centroid_hz"] for c in candidates], dtype=np.float64)
    vecs = np.stack([c["profile"]["spec_vec"] for c in candidates], axis=0)

    med_f0_st = float(np.median(f0_sts))
    med_f0_hz = 100.0 * (2.0 ** (med_f0_st / 12.0))
    med_cent = float(np.median(cents))
    med_vec = np.median(vecs, axis=0)
    med_vec = med_vec / (float(np.linalg.norm(med_vec)) + 1e-8)

    cos_sims = vecs @ med_vec
    med_cos = float(np.median(cos_sims))
    mad_cos = float(np.median(np.abs(cos_sims - med_cos))) + 1e-4
    # Адаптивный порог тембрального сходства: не строже min_timbre_cos и учитывает естественный разброс.
    dyn_cos_thr = max(0.80, min(min_timbre_cos, med_cos - 3.2 * 1.4826 * mad_cos))

    kept: list[dict[str, Any]] = []
    reasons = {"f0_shift": 0, "f0_span": 0, "centroid": 0, "timbre": 0}

    for cand, cos_v in zip(candidates, cos_sims):
        prof = cand["profile"]
        df0 = abs(prof["f0_st"] - med_f0_st)
        dcent = abs(math.log2(max(100.0, prof["centroid_hz"]) / max(100.0, med_cent)))

        if df0 > max_f0_dev_st:
            reasons["f0_shift"] += 1
            continue
        if prof["f0_span_st"] > max_f0_span_st:
            reasons["f0_span"] += 1
            continue
        if dcent > max_centroid_oct:
            reasons["centroid"] += 1
            continue
        if float(cos_v) < dyn_cos_thr:
            reasons["timbre"] += 1
            continue
        kept.append(cand)

    # Страховка: если диктор сам по себе очень выразительный и осталось меньше 30% клипов,
    # не допускаем обнуления — берём лучшие 50% по близости к медианному центру.
    if len(kept) < max(15, int(len(candidates) * 0.30)):
        scored: list[tuple[float, dict[str, Any]]] = []
        for cand, cos_v in zip(candidates, cos_sims):
            prof = cand["profile"]
            df0 = abs(prof["f0_st"] - med_f0_st) / max(0.5, max_f0_dev_st)
            dcent = abs(math.log2(max(100.0, prof["centroid_hz"]) / max(100.0, med_cent))) / max(0.1, max_centroid_oct)
            dcos = (1.0 - float(cos_v)) / 0.15
            scored.append((df0 + dcent + dcos, cand))
        scored.sort(key=lambda x: x[0])
        kept = [c for _, c in scored[: max(15, len(candidates) // 2)]]

    stats = {
        "applied": True,
        "input_clips": len(candidates),
        "kept_clips": len(kept),
        "rejected_clips": len(candidates) - len(kept),
        "median_f0_hz": round(med_f0_hz, 1),
        "median_centroid_hz": round(med_cent, 0),
        "median_timbre_cos": round(med_cos, 4),
        "timbre_cos_threshold": round(dyn_cos_thr, 4),
        "rejected_by_reason": reasons,
    }
    return kept, stats


def _split_long_audio_vad(
    wav: np.ndarray,
    sr: int,
    min_dur_s: float = 1.8,
    max_dur_s: float = 10.5,
) -> list[np.ndarray]:
    """Разрезает длинную запись диктора по паузам на обучающие фрагменты 1.8..10.5 с."""
    hop = max(1, int(sr * 0.020))  # 20 мс шаг
    n_frames = wav.size // hop
    if n_frames < 10:
        return []
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thr = max(0.004, float(np.percentile(rms, 15)) * 2.4)
    is_speech = rms >= thr

    # Объединяем речевые участки, разделённые короткими паузами < 320 мс (16 фреймов).
    min_pause_frames = 16
    raw_segments: list[tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    silent_run = 0
    for i, sp in enumerate(is_speech):
        if sp:
            if not in_seg:
                in_seg = True
                seg_s = i
            silent_run = 0
        else:
            if in_seg:
                silent_run += 1
                if silent_run >= min_pause_frames:
                    seg_e = i - silent_run + 1
                    raw_segments.append((seg_s, seg_e))
                    in_seg = False
                    silent_run = 0
    if in_seg:
        raw_segments.append((seg_s, n_frames))

    # Сливаем короткие сегменты в фразы до max_dur_s и режем слишком длинные по самым тихим точкам.
    min_f = int(min_dur_s / 0.020)
    max_f = int(max_dur_s / 0.020)
    pad_f = 5  # 100 мс запас по краям

    chunks: list[np.ndarray] = []
    cur_s, cur_e = -1, -1

    def _emit(s_f: int, e_f: int) -> None:
        if e_f - s_f < min_f:
            return
        if e_f - s_f <= max_f:
            a = max(0, (s_f - pad_f) * hop)
            b = min(wav.size, (e_f + pad_f) * hop)
            chunks.append(wav[a:b].copy())
            return
        # Длинный отрезок делим по минимуму энергии в средней трети.
        mid_lo = s_f + (e_f - s_f) // 3
        mid_hi = s_f + (2 * (e_f - s_f)) // 3
        cut = mid_lo + int(np.argmin(rms[mid_lo:mid_hi]))
        _emit(s_f, cut)
        _emit(cut, e_f)

    for s_f, e_f in raw_segments:
        if cur_s < 0:
            cur_s, cur_e = s_f, e_f
        elif (e_f - cur_s) <= max_f and (s_f - cur_e) <= 35:
            cur_e = e_f
        else:
            _emit(cur_s, cur_e)
            cur_s, cur_e = s_f, e_f
    if cur_s >= 0:
        _emit(cur_s, cur_e)
    return chunks


_STRICT_NON_RU_RE = re.compile(r"[A-Za-z0-9\u0370-\u03FF=+*/^_<>%@#\[\]{}|~]")
_STRICT_ABBR_RE = re.compile(r"(?<![А-Яа-яЁё])[А-ЯЁ]{2,}(?![А-Яа-яЁё])")
_RU_WORD_RE = re.compile(r"[А-Яа-яЁё]+")


def _is_strict_russian_utterance(text: str) -> bool:
    """Проверяет, что фраза состоит из чистой русской речи (>=18 симв, >=3 слова) без формул и аббревиатур."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) < 18:
        return False
    if _STRICT_NON_RU_RE.search(clean):
        return False
    # Отбрасываем учебные/физические аббревиатуры (РБ, ЭДС, КПД, МКТ), которые читаются по буквам.
    if _STRICT_ABBR_RE.search(clean):
        return False
    words = _RU_WORD_RE.findall(clean)
    return len(words) >= 3


def _register_windows_cuda_dlls() -> None:
    """Добавляет каталоги torch/lib и nvidia/*/bin из текущего .venv в PATH/DLL-поиск для ctranslate2 (Windows)."""
    venv_site = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    candidate_dirs = [venv_site / "torch" / "lib"]
    nvidia_dir = venv_site / "nvidia"
    if nvidia_dir.is_dir():
        for bin_dir in nvidia_dir.glob("*/bin"):
            candidate_dirs.append(bin_dir)

    extra_paths: list[str] = []
    for d in candidate_dirs:
        if d.is_dir():
            s = str(d)
            extra_paths.append(s)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(s)
                except OSError:
                    pass
    if extra_paths:
        os.environ["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + os.environ.get("PATH", "")


def _slice_and_transcribe_with_whisper(
    audio_files: list[Path],
    out_slices_dir: Path,
    target_sr: int,
    model_size: str = "large-v3-turbo",
    min_dur: float = 1.2,
    max_dur: float = 11.5,
    strict_russian: bool = True,
) -> list[tuple[Path, str]]:
    """Нарезает сырые аудиозаписи строго по границам слов (word_timestamps Whisper) и фильтрует чистые фразы."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Для нарезки и расшифровки сырого аудио установите faster-whisper (MIT): "
            "pip install faster-whisper"
        ) from exc

    import torch

    _register_windows_cuda_dlls()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"[Whisper] Загрузка {model_size} ({device}, {compute_type}, word_timestamps=True) ...", flush=True)
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        if device == "cuda":
            print(f"[Whisper] Предупреждение CUDA ({exc}), переключение на CPU int8 ...", flush=True)
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
        else:
            raise

    # Очищаем старые временные нарезки, чтобы исключить хвосты от прежних прогонов.
    for old in out_slices_dir.glob("raw_*.wav"):
        try:
            old.unlink()
        except OSError:
            pass

    eff_min = max(1.8, min_dur)
    eff_max = min(10.5, max_dur)
    pad_samples = int(target_sr * 0.080)
    pairs: list[tuple[Path, str]] = []
    rejected_filter = 0

    for f_idx, af in enumerate(audio_files, start=1):
        wav = _load_audio_mono(af, target_sr)
        if wav.size < int(target_sr * eff_min):
            continue

        # Передаём в faster-whisper готовый float32-массив 16 кГц (без внутреннего PyAV decode_audio),
        # чтобы не зависеть от версии пакета `av` (TypeError: metadata_errors).
        wav_16k = _load_audio_mono(af, 16000) if target_sr != 16000 else wav
        segs, _ = model.transcribe(
            wav_16k,
            language="ru",
            beam_size=3,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
        )

        # Собираем проверенные слова с точными временными границами.
        words_stream: list[tuple[float, float, str]] = []
        for seg in segs:
            if (
                getattr(seg, "no_speech_prob", 0.0) > 0.45
                or getattr(seg, "avg_logprob", 0.0) < -0.55
                or getattr(seg, "compression_ratio", 0.0) > 2.2
            ):
                continue
            seg_words = getattr(seg, "words", None) or []
            for w in seg_words:
                w_txt = str(getattr(w, "word", "") or "")
                w_s = float(getattr(w, "start", 0.0) or 0.0)
                w_e = float(getattr(w, "end", 0.0) or 0.0)
                if w_txt.strip() and w_e > w_s:
                    words_stream.append((w_s, w_e, w_txt))

        if not words_stream:
            continue

        def _flush_phrase(buf: list[tuple[float, float, str]]) -> None:
            nonlocal rejected_filter
            if not buf:
                return
            p_start = buf[0][0]
            p_end = buf[-1][1]
            dur = p_end - p_start
            if dur < eff_min or dur > eff_max:
                return
            txt = re.sub(r"\s+", " ", "".join(x[2] for x in buf)).strip()
            if strict_russian and not _is_strict_russian_utterance(txt):
                rejected_filter += 1
                return
            if not strict_russian and len(txt) < 8:
                rejected_filter += 1
                return

            s_idx = max(0, int(round(p_start * target_sr)) - pad_samples)
            e_idx = min(wav.size, int(round(p_end * target_sr)) + pad_samples)
            clip_wav = wav[s_idx:e_idx].copy()
            if clip_wav.size < int(target_sr * min_dur):
                return
            cp = out_slices_dir / f"raw_{len(pairs) + 1:05d}.wav"
            _save_wav16(cp, clip_wav, target_sr)
            pairs.append((cp, txt))

        buf: list[tuple[float, float, str]] = []
        for wi, w_item in enumerate(words_stream):
            w_s, w_e, w_txt = w_item
            if not buf:
                buf.append(w_item)
                continue

            cur_start = buf[0][0]
            prev_end = buf[-1][1]
            gap_before = w_s - prev_end
            cur_dur = prev_end - cur_start
            new_dur = w_e - cur_start
            prev_tail = buf[-1][2].strip()

            # Принудительный разрыв перед словом, если превышаем максимальную длительность.
            if new_dur > eff_max:
                if gap_before >= 0.08 and cur_dur >= eff_min:
                    _flush_phrase(buf)
                    buf = [w_item]
                else:
                    # Если нет даже короткой паузы в 80 мс, сбрасываем перетянутый кусок без обрыва слова.
                    buf = [w_item]
                continue

            # Если до этого слова была пауза >= 0.28 с и уже накоплена достаточная длина — начинаем новую фразу.
            if gap_before >= 0.28 and cur_dur >= max(eff_min, 3.0):
                _flush_phrase(buf)
                buf = [w_item]
                continue

            buf.append(w_item)
            w_strip = w_txt.strip()
            now_dur = w_e - cur_start
            next_gap = (words_stream[wi + 1][0] - w_e) if (wi + 1 < len(words_stream)) else 9.9

            # Разрыв по знаку конца предложения (. ! ? …) или по запятой/тире ближе к потолку длительности.
            if now_dur >= eff_min and w_strip and w_strip[-1] in ".!?…":
                _flush_phrase(buf)
                buf = []
            elif now_dur >= (eff_max - 1.5) and w_strip and w_strip[-1] in ",;—–-" and next_gap >= 0.08:
                _flush_phrase(buf)
                buf = []

        _flush_phrase(buf)

        if f_idx % 25 == 0 or f_idx == len(audio_files):
            print(
                f"  [Whisper] Файл {f_idx}/{len(audio_files)}: получено чистых фраз={len(pairs)} "
                f"(отфильтровано формул/шума={rejected_filter})",
                flush=True,
            )

    # Сохраняем кэш нарезки в whisper_slices.jsonl, чтобы при повторном подборе порогов не гонять Whisper заново.
    manifest_path = out_slices_dir / "whisper_slices.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        for cp, txt in pairs:
            mf.write(json.dumps({"wav": cp.name, "text": txt}, ensure_ascii=False) + "\n")
    return pairs


def _load_cached_whisper_slices(out_slices_dir: Path, strict_russian: bool) -> list[tuple[Path, str]]:
    """Загружает готовые пары из whisper_slices.jsonl (или сохранённых raw_*.wav) с применением фильтра текста."""
    manifest_path = out_slices_dir / "whisper_slices.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Не найден кэш нарезки {manifest_path}.")
    pairs: list[tuple[Path, str]] = []
    rejected = 0
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        wp = out_slices_dir / rec["wav"]
        txt = str(rec.get("text") or "").strip()
        if not wp.is_file():
            continue
        if strict_russian and not _is_strict_russian_utterance(txt):
            rejected += 1
            continue
        if not strict_russian and len(txt) < 8:
            rejected += 1
            continue
        pairs.append((wp, txt))
    print(f"[Кэш Whisper] Загружено {len(pairs)} фраз из {manifest_path.name} (отфильтровано={rejected}).", flush=True)
    return pairs


def _transcribe_clips_whisper(clip_paths: list[Path], model_size: str = "large-v3-turbo") -> dict[Path, str]:
    """Расшифровывает нарезанные WAV-клипы локально на GPU через faster-whisper (MIT)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Для авторасшифровки сырого аудио установите faster-whisper (MIT): "
            "pip install faster-whisper"
        ) from exc

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"[Whisper] Загрузка {model_size} ({device}, {compute_type}) ...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    results: dict[Path, str] = {}
    for idx, p in enumerate(clip_paths, start=1):
        segs, _ = model.transcribe(str(p), language="ru", beam_size=3, vad_filter=False)
        texts: list[str] = []
        ok = True
        for seg in segs:
            if getattr(seg, "no_speech_prob", 0.0) > 0.65 or getattr(seg, "avg_logprob", 0.0) < -0.95:
                ok = False
                break
            texts.append(seg.text.strip())
        full = re.sub(r"\s+", " ", " ".join(texts)).strip()
        if ok and len(full) >= 8:
            results[p] = full
        if idx % 50 == 0 or idx == len(clip_paths):
            print(f"  Расшифровано {idx}/{len(clip_paths)} (принято {len(results)})", flush=True)
    return results


def _build_training_config(sample_rate: int, pmap: dict[str, list[int]], voice_name: str) -> dict[str, Any]:
    """Создаёт config.json формата Piper 1.5 VITS для 22050 (fine-tune) и 44100/48000 Гц (с нуля)."""
    if sample_rate >= 44100:
        hop_length = 512
        win_length = 2048
        filter_length = 2048
        upsample_rates = [8, 8, 4, 2]
        upsample_kernels = [16, 16, 8, 4]
        upsample_init_ch = 512
        resblock = "1"
        resblock_kernels = [3, 7, 11]
        resblock_dilations = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
        quality = "high"
    else:
        # Точные гиперпараметры официальных CC0-чекпоинтов Piper 1.5 (dmitri / denis).
        hop_length = 256
        win_length = 1024
        filter_length = 1024
        upsample_rates = [8, 8, 4]
        upsample_kernels = [16, 16, 8]
        upsample_init_ch = 256
        resblock = "2"
        resblock_kernels = [3, 5, 7]
        resblock_dilations = [[1, 2], [2, 6], [3, 12]]
        quality = "medium"

    return {
        "audio": {
            "sample_rate": sample_rate,
            "quality": quality,
            "filter_length": filter_length,
            "hop_length": hop_length,
            "win_length": win_length,
            "n_mel_channels": 80,
            "mel_fmin": 0.0,
            "mel_fmax": None,
        },
        "model": {
            "inter_channels": 192,
            "hidden_channels": 192,
            "filter_channels": 768,
            "n_heads": 2,
            "n_layers": 6,
            "kernel_size": 3,
            "p_dropout": 0.1,
            "resblock": resblock,
            "resblock_kernel_sizes": resblock_kernels,
            "resblock_dilation_sizes": resblock_dilations,
            "upsample_rates": upsample_rates,
            "upsample_initial_channel": upsample_init_ch,
            "upsample_kernel_sizes": upsample_kernels,
            "n_layers_q": 3,
            "use_spectral_norm": False,
            "gin_channels": 0,
            "use_sdp": True,
            "use_mrd": True,
        },
        "espeak": {"voice": "ru"},
        "phoneme_type": "reederfb_ru_ipa",
        "g2p_version": 2,
        "num_symbols": 256,
        "num_speakers": 1,
        "speaker_id_map": {},
        "hop_length": hop_length,
        "inference": {
            "noise_scale": 0.667,
            "length_scale": 1.0,
            "noise_w": 0.80,
        },
        "language": {
            "code": "ru_RU",
            "family": "ru",
            "region": "RU",
            "name_native": "Русский",
            "name_english": "Russian",
            "country_english": "Russia",
        },
        "dataset": voice_name,
        "phoneme_id_map": pmap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Подготовка датасета (WAV + акцентуация + наш ru_ipa_g2p) в формат dataset.jsonl для train_vits.py."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--ljspeech", type=Path, help="Папка LJSpeech (wavs/ + metadata.csv).")
    src_group.add_argument("--raw-audio", type=Path, help="Файл или папка с сырым аудио диктора.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Выходная папка подготовленного датасета.")
    parser.add_argument("--voice-name", default="custom_ru_voice", help="Идентификатор голоса.")
    parser.add_argument(
        "--sample-rate",
        type=int,
        choices=[22050, 44100, 48000],
        default=22050,
        help="Целевая частота дискретизации (22050 для fine-tune; 44100/48000 для обучения с нуля).",
    )
    parser.add_argument("--whisper-model", default="large-v3-turbo", help="Модель faster-whisper (только для --raw-audio).")
    parser.add_argument("--min-dur", type=float, default=1.2, help="Минимальная длительность клипа (с).")
    parser.add_argument("--max-dur", type=float, default=11.5, help="Максимальная длительность клипа (с).")
    parser.add_argument(
        "--no-consistency-filter",
        action="store_true",
        help="Отключить автоматический фильтр однородности голоса (F0 / тембр / микрофон).",
    )
    parser.add_argument(
        "--max-f0-dev-st",
        type=float,
        default=3.2,
        help="Макс. отклонение медианного F0 клипа от ядра диктора в полутонах (по умолчанию 3.2).",
    )
    parser.add_argument(
        "--max-f0-span-st",
        type=float,
        default=15.5,
        help="Макс. интонационный разброс F0 (p90-p10) внутри клипа в полутонах (по умолчанию 15.5).",
    )
    parser.add_argument(
        "--reuse-slices",
        action="store_true",
        help="Переиспользовать готовый _raw_slices/whisper_slices.jsonl без повторного запуска Whisper.",
    )
    parser.add_argument(
        "--denoise",
        choices=["spectral", "off"],
        default="spectral",
        help="Режим шумоподавления перед нарезкой/обучением (по умолчанию spectral — фильтр Винера на SciPy).",
    )
    parser.add_argument(
        "--denoise-strength",
        type=float,
        default=0.72,
        help="Сила спектрального шумоподавления [0.0..1.0] (по умолчанию 0.72).",
    )
    parser.add_argument(
        "--min-snr-db",
        type=float,
        default=16.0,
        help="Минимальный SNR клипа после очистки в дБ (по умолчанию 16.0).",
    )
    parser.add_argument(
        "--allow-non-cyrillic",
        action="store_true",
        help="Не отбрасывать фразы с латиницей/цифрами при нарезке --raw-audio.",
    )
    args = parser.parse_args()

    pmap = _load_base_phoneme_id_map()
    out_dir: Path = args.output_dir.resolve()
    clean_wavs_dir = out_dir / "wavs"
    clean_wavs_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[Path, str]] = []

    if args.ljspeech:
        lj_dir = args.ljspeech.resolve()
        meta_path = lj_dir / "metadata.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Не найден файл {meta_path}")
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|")
            cid = parts[0].strip()
            txt = parts[-1].strip()
            wav_p = lj_dir / "wavs" / (cid if cid.endswith(".wav") else f"{cid}.wav")
            if wav_p.is_file() and txt:
                pairs.append((wav_p, txt))
        # Переносим информацию о лицензии, если она есть в исходной папке.
        lic_src = lj_dir / "dataset_license.json"
        if lic_src.is_file():
            (out_dir / "dataset_license.json").write_text(lic_src.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        raw_path = args.raw_audio.resolve()
        audio_files = [raw_path] if raw_path.is_file() else sorted(
            p for p in raw_path.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not audio_files:
            raise FileNotFoundError(f"Не найдено аудиофайлов в {raw_path}")
        # Переносим dataset_license.json из папки --raw-audio или её родителя (например <name>_raw/wavs).
        for lic_cand in (raw_path / "dataset_license.json", raw_path.parent / "dataset_license.json"):
            if lic_cand.is_file():
                (out_dir / "dataset_license.json").write_text(lic_cand.read_text(encoding="utf-8"), encoding="utf-8")
                break
        tmp_clips_dir = out_dir / "_raw_slices"
        tmp_clips_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = tmp_clips_dir / "whisper_slices.jsonl"
        if args.reuse_slices and manifest_path.is_file():
            pairs = _load_cached_whisper_slices(tmp_clips_dir, strict_russian=not args.allow_non_cyrillic)
        else:
            print(f"[Нарезка Whisper] Обнаружено {len(audio_files)} исходных аудиофайлов. Запуск word_timestamps ...")
            pairs = _slice_and_transcribe_with_whisper(
                audio_files=audio_files,
                out_slices_dir=tmp_clips_dir,
                target_sr=args.sample_rate,
                model_size=args.whisper_model,
                min_dur=args.min_dur,
                max_dur=args.max_dur,
                strict_russian=not args.allow_non_cyrillic,
            )

    print(
        f"[Подготовка] Анализ и очистка {len(pairs)} клипов (sr={args.sample_rate} Гц, "
        f"denoise={args.denoise}:{args.denoise_strength:.2f}, min_snr={args.min_snr_db:.1f} дБ, "
        f"silero-stress + ru_ipa_g2p v2) ..."
    )
    candidates: list[dict[str, Any]] = []
    skipped_basic = 0
    skipped_snr = 0
    snr_before_vals: list[float] = []
    snr_after_vals: list[float] = []

    for idx, (src_wav, raw_text) in enumerate(pairs, start=1):
        wav = _load_audio_mono(src_wav, args.sample_rate)
        wav, snr_before, snr_after = _clean_and_normalize_clip(
            wav,
            args.sample_rate,
            denoise_mode=args.denoise,
            denoise_strength=args.denoise_strength,
        )
        dur = float(wav.size) / float(args.sample_rate)
        if dur < args.min_dur or dur > args.max_dur:
            skipped_basic += 1
            continue
        if snr_after < args.min_snr_db:
            skipped_snr += 1
            continue

        profile = _extract_voice_profile(wav, args.sample_rate)
        if profile is None:
            skipped_basic += 1
            continue

        snr_before_vals.append(snr_before)
        snr_after_vals.append(snr_after)
        stressed = apply_russian_stress(raw_text)
        ipa = russian_text_to_ipa(stressed, legacy_piper_hacks=False)
        phoneme_ids = text_to_piper_ids(stressed, pmap, legacy_piper_hacks=False)
        if len(phoneme_ids) < 6:
            skipped_basic += 1
            continue

        candidates.append(
            {
                "wav": wav,
                "text": raw_text,
                "stressed_text": stressed,
                "ipa": ipa,
                "phoneme_ids": phoneme_ids,
                "duration_sec": round(dur, 3),
                "profile": profile,
            }
        )
        if idx % 200 == 0 or idx == len(pairs):
            print(f"  Проанализировано {idx}/{len(pairs)} (валидных {len(candidates)})", flush=True)

    if not candidates:
        raise RuntimeError("После базовой фильтрации не осталось ни одного валидного обучающего клипа.")

    if args.no_consistency_filter:
        filtered = candidates
        cons_stats: dict[str, Any] = {"applied": False}
    else:
        filtered, cons_stats = _filter_voice_consistency(
            candidates,
            max_f0_dev_st=args.max_f0_dev_st,
            max_f0_span_st=args.max_f0_span_st,
        )
        print(
            f"[Однородность голоса] Ядро диктора: F0={cons_stats.get('median_f0_hz')} Гц, "
            f"центроид={cons_stats.get('median_centroid_hz'):.0f} Гц, "
            f"сходство тембра={cons_stats.get('median_timbre_cos'):.3f} "
            f"(порог {cons_stats.get('timbre_cos_threshold'):.3f})"
        )
        print(
            f"  Оставлено {cons_stats.get('kept_clips')}/{cons_stats.get('input_clips')} клипов, "
            f"отсеяно выбросов: {cons_stats.get('rejected_clips')} "
            f"({cons_stats.get('rejected_by_reason')})"
        )

    # Очищаем старые utt_*.wav перед записью чистого набора, чтобы не оставалось «хвостов» от прошлых запусков.
    for old_wav in clean_wavs_dir.glob("utt_*.wav"):
        try:
            old_wav.unlink()
        except OSError:
            pass

    records: list[dict[str, Any]] = []
    total_sec = 0.0
    for cand in filtered:
        dst_name = f"utt_{len(records) + 1:05d}.wav"
        dst_wav = clean_wavs_dir / dst_name
        _save_wav16(dst_wav, cand["wav"], args.sample_rate)
        records.append(
            {
                "audio_path": f"wavs/{dst_name}",
                "text": cand["text"],
                "stressed_text": cand["stressed_text"],
                "ipa": cand["ipa"],
                "phoneme_ids": cand["phoneme_ids"],
                "speaker_id": 0,
                "duration_sec": cand["duration_sec"],
            }
        )
        total_sec += cand["duration_sec"]

    # Сохраняем честное превью чистого датасета из 8 равномерно разнесённых клипов.
    if filtered:
        step = max(1, len(filtered) // 8)
        sample_clips = [filtered[i]["wav"] for i in range(0, len(filtered), step)][:8]
        pause = np.zeros(int(args.sample_rate * 0.35), dtype=np.float32)
        preview_clean = np.concatenate([np.concatenate([w, pause]) for w in sample_clips])
        _save_wav16(out_dir / "preview_clean.wav", preview_clean, args.sample_rate)

    jsonl_path = out_dir / "dataset.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    med_snr_before = round(float(np.median(snr_before_vals)), 2) if snr_before_vals else 0.0
    med_snr_after = round(float(np.median(snr_after_vals)), 2) if snr_after_vals else 0.0
    cons_stats["denoise_mode"] = args.denoise
    cons_stats["denoise_strength"] = round(float(args.denoise_strength), 3)
    cons_stats["min_snr_db"] = round(float(args.min_snr_db), 2)
    cons_stats["snr_before_db"] = med_snr_before
    cons_stats["snr_after_db"] = med_snr_after
    cons_stats["skipped_snr"] = skipped_snr

    cfg = _build_training_config(args.sample_rate, pmap, args.voice_name)
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "consistency_report.json").write_text(
        json.dumps(cons_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    skipped_total = skipped_basic + skipped_snr + (len(candidates) - len(filtered))
    print(
        f"\n[Готово] Подготовлено {len(records)} чистых клипов ({total_sec / 60.0:.2f} мин, "
        f"SNR медиана: {med_snr_before:.1f} -> {med_snr_after:.1f} дБ; "
        f"пропущено всего {skipped_total}: базово={skipped_basic}, низкий SNR={skipped_snr}, "
        f"выбросы голоса={len(candidates) - len(filtered)})."
    )
    print(f"  dataset.jsonl:     {jsonl_path}")
    print(f"  config.json:       {out_dir / 'config.json'}")
    print(f"  preview_clean.wav: {out_dir / 'preview_clean.wav'}")


if __name__ == "__main__":
    main()
