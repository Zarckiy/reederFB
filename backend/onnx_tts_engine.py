"""Офлайн-движок ONNX VITS (Piper CC0 / пользовательские .onnx) для reederFB (Windows).

Работает поверх чистого Microsoft ONNX Runtime (лицензия MIT) и нашего собственного
русского IPA G2P (ru_ipa_g2p.py) — без espeak-ng (GPLv3) и без CC-BY-NC моделей.
Поддерживает:
- официальный каталог лицензионно чистых CC0-голосов (ru_RU-dmitri-medium, ru_RU-denis-medium);
- загрузку моделей в models/onnx_voices/<id>/ и импорт пользовательских .onnx + .onnx.json;
- полную совместимость с нашей контурной интонацией (!, ?, ?!, …), паузами,
  словарём ударений, фамилиями, «Аудиоспектаклем» и экспортом WAV.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Tuple

import numpy as np

from .config import ONNX_VOICES_DIR, ensure_directories
from .intonation import (
    apply_segment_intonation,
    split_paragraph_for_prosody,
)
from .ru_ipa_g2p import text_to_piper_ids

# Официальный каталог строго проверенных CC0-голосов (Public Domain — 100% безопасно для публичного APK).
ONNX_VOICE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "ru_RU-dmitri-medium",
        "speaker_id": "onnx:ru_RU-dmitri-medium",
        "name": "Дмитрий (ONNX · CC0)",
        "gender": "male",
        "hint": "Чистый мужской голос Piper VITS (CC0 Public Domain, без espeak-ng).",
        "license": "CC0-1.0",
        "size_mb": 63,
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx",
        "config_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json",
    },
    {
        "id": "ru_RU-denis-medium",
        "speaker_id": "onnx:ru_RU-denis-medium",
        "name": "Денис (ONNX · CC0)",
        "gender": "male",
        "hint": "Спокойный мужской диктор Piper VITS (CC0 Public Domain, без espeak-ng).",
        "license": "CC0-1.0",
        "size_mb": 63,
        "onnx_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
        "config_url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json",
    },
]

_SAFE_VOICE_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")
logger = logging.getLogger("reederfb.tts.onnx")


# Калибровочный базовый темп голосов каталога (выравнивает скорость ONNX под книжный темп Silero v5).
# Голос ru_RU-dmitri-medium сам по себе говорит на ~20-22% быстрее Silero и Дениса.
_VOICE_BASE_LENGTH_SCALE: dict[str, float] = {
    "ru_RU-dmitri-medium": 1.15,
    "ru_RU-denis-medium": 1.05,
}


def _rate_to_length_scale(silero_rate: str, base_scale: float = 1.0, voice_id: str = "") -> float:
    """Переводит настройку темпа читалки в VITS length_scale (>1 медленнее, <1 быстрее)."""
    mapping = {
        "x-slow": 1.50,
        "slow": 1.32,
        "90%": 1.14,
        "medium": 1.00,
        "110%": 0.90,
        "fast": 0.80,
    }
    voice_cal = _VOICE_BASE_LENGTH_SCALE.get(voice_id or "", 1.0)
    mult = mapping.get(silero_rate or "medium", 1.0)
    return float(max(0.65, min(1.85, base_scale * voice_cal * mult)))


def _resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Качественный ресемплинг моно-сигнала (обычно 22050 -> 48000 Гц)."""
    if orig_sr == target_sr or wav.size == 0:
        return wav.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(orig_sr, target_sr)
        return resample_poly(wav.astype(np.float64), target_sr // g, orig_sr // g).astype(np.float32)
    except Exception:
        new_len = max(1, int(round(wav.size * (float(target_sr) / float(orig_sr)))))
        x_old = np.linspace(0.0, 1.0, wav.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        return np.interp(x_new, x_old, wav).astype(np.float32)


def _apply_biquad_filter(wav: np.ndarray, b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> np.ndarray:
    """Применяет биквадратный IIR-фильтр (scipy.signal.sosfilt) для коррекции чёткости ONNX-голосов."""
    if wav.size == 0:
        return wav
    try:
        from scipy.signal import sosfilt

        sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
        return sosfilt(sos, wav.astype(np.float64)).astype(np.float32)
    except Exception:
        return wav


def _biquad_peak(wav: np.ndarray, sr: int, fc: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    if abs(gain_db) < 0.1 or wav.size == 0:
        return wav
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    return _apply_biquad_filter(
        wav,
        1.0 + alpha * a_amp,
        -2.0 * cw,
        1.0 - alpha * a_amp,
        1.0 + alpha / a_amp,
        -2.0 * cw,
        1.0 - alpha / a_amp,
    )


def _biquad_high_shelf(wav: np.ndarray, sr: int, fc: float, gain_db: float, q: float = 0.707) -> np.ndarray:
    if abs(gain_db) < 0.1 or wav.size == 0:
        return wav
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    sq_a = math.sqrt(a_amp)
    return _apply_biquad_filter(
        wav,
        a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw + 2.0 * sq_a * alpha),
        -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cw),
        a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw - 2.0 * sq_a * alpha),
        (a_amp + 1.0) - (a_amp - 1.0) * cw + 2.0 * sq_a * alpha,
        2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cw),
        (a_amp + 1.0) - (a_amp - 1.0) * cw - 2.0 * sq_a * alpha,
    )


def _enhance_onnx_clarity(wav: np.ndarray, sr: int, voice_id: str) -> np.ndarray:
    """Выравнивает частотную ясность и громкость ONNX-голосов 22 кГц под эталон Silero v5 (48 кГц).

    У ru_RU-denis-medium исходный спектр имеет завал на -9..-10 дБ в полосе 3-9 кГц (согласные звучат глухо);
    у ru_RU-dmitri-medium ослаблен грудной фундамент (150-260 Гц) и снижен общий уровень RMS.
    """
    if wav.size == 0:
        return wav
    if voice_id == "ru_RU-denis-medium":
        out = _biquad_peak(wav, sr, 3600.0, 4.5, q=0.9)
        out = _biquad_high_shelf(out, sr, 6000.0, 5.5, q=0.707)
        out = _biquad_peak(out, sr, 240.0, -1.5, q=1.0)
        gain = 1.12
    elif voice_id == "ru_RU-dmitri-medium":
        out = _biquad_peak(wav, sr, 180.0, 3.0, q=0.85)
        out = _biquad_peak(out, sr, 3400.0, 2.0, q=1.0)
        gain = 1.25
    else:
        out = wav
        gain = 1.05

    out = (out * gain).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = (np.tanh(out / 0.95) * 0.95).astype(np.float32)
    return out


def _trim_segment_edges(wav: np.ndarray, sr: int) -> np.ndarray:
    """Обрезает краевую тишину VITS-сегмента без срезания тихих глухих согласных («с», «ф», «х», «щ»).

    У моделей Piper фоновый шум тишины на краях составляет ~0.0001-0.0003, а начальные глухие
    фрикативные согласные начинаются с ~0.0015-0.005. Порог 0.0012 и запас 26 мс в начале / 22 мс
    в конце надёжно сохраняют атаку согласных и точный контроль пауз между сегментами.
    """
    keep_start = int(sr * 0.026)
    keep_end = int(sr * 0.022)
    fade = max(16, int(sr * 0.003))
    n = wav.size
    if n <= keep_start + keep_end:
        return wav
    non_silent = np.flatnonzero(np.abs(wav) >= 0.0012)
    if non_silent.size == 0:
        return wav
    start = max(0, int(non_silent[0]) - keep_start)
    end = min(n, int(non_silent[-1]) + keep_end + 1)
    out = wav[start:end].copy()
    f = min(fade, out.size // 4)
    if f > 1:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


class OnnxVitsBookEngine:
    """Потокобезопасный менеджер и синтезатор ONNX VITS-голосов (MIT ONNX Runtime)."""

    def __init__(self, cache_capacity: int = 32) -> None:
        self._lock = threading.RLock()
        self._loaded_voice_id: str | None = None
        self._session: Any = None
        self._voice_cfg: dict[str, Any] = {}
        self._cache: OrderedDict[tuple[Any, ...], Tuple[np.ndarray, int]] = OrderedDict()
        self._cache_capacity = cache_capacity

    def clear_cache(self) -> None:
        """Сбрасывает LRU-кэш синтезированных фраз."""
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _voice_dir(voice_id: str) -> Path:
        safe = _SAFE_VOICE_ID_RE.sub("", voice_id or "").strip(".")
        if not safe:
            raise ValueError("Некорректный идентификатор ONNX-голоса.")
        return ONNX_VOICES_DIR / safe

    def list_installed_voices(self) -> list[dict[str, Any]]:
        """Возвращает список установленных ONNX-голосов в models/onnx_voices/."""
        ensure_directories()
        catalog_by_id = {c["id"]: c for c in ONNX_VOICE_CATALOG}
        installed: list[dict[str, Any]] = []

        for d in sorted(ONNX_VOICES_DIR.iterdir()):
            if not d.is_dir():
                continue
            onnx_path = d / "model.onnx"
            cfg_path = d / "model.onnx.json"
            if not (onnx_path.is_file() and cfg_path.is_file()):
                continue

            vid = d.name
            meta_path = d / "meta.json"
            meta: dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    meta = {}

            cat = catalog_by_id.get(vid, {})
            size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 1)
            installed.append(
                {
                    "id": vid,
                    "speaker_id": f"onnx:{vid}",
                    "name": meta.get("name") or cat.get("name") or f"{vid} (ONNX)",
                    "gender": meta.get("gender") or cat.get("gender") or "male",
                    "hint": meta.get("hint") or cat.get("hint") or "Локальный ONNX VITS голос.",
                    "license": meta.get("license") or cat.get("license") or "Custom",
                    "size_mb": size_mb,
                    "installed": True,
                }
            )
        return installed

    def get_catalog_status(self) -> list[dict[str, Any]]:
        """Возвращает каталог CC0-голосов + все импортированные пользовательские ONNX-голоса."""
        installed_map = {v["id"]: v for v in self.list_installed_voices()}
        result: list[dict[str, Any]] = []
        seen: set[str] = set()

        for cat in ONNX_VOICE_CATALOG:
            vid = cat["id"]
            seen.add(vid)
            inst = installed_map.get(vid)
            result.append(
                {
                    "id": vid,
                    "speaker_id": cat["speaker_id"],
                    "name": cat["name"],
                    "gender": cat["gender"],
                    "hint": cat["hint"],
                    "license": cat["license"],
                    "size_mb": inst["size_mb"] if inst else cat["size_mb"],
                    "installed": inst is not None,
                    "is_custom": False,
                }
            )

        for vid, inst in installed_map.items():
            if vid in seen:
                continue
            result.append({**inst, "is_custom": True})
        return result

    def list_speaker_options(self) -> list[dict[str, str]]:
        """Возвращает установленные ONNX-голоса в формате SpeakerOption для UI читалки."""
        return [
            {
                "id": v["speaker_id"],
                "gender": v["gender"],
                "name": v["name"],
                "hint": v["hint"],
            }
            for v in self.list_installed_voices()
        ]

    def install_catalog_voice(self, voice_id: str) -> dict[str, Any]:
        """Скачивает проверенный CC0-голос из официального каталога HuggingFace."""
        ensure_directories()
        cat = next((c for c in ONNX_VOICE_CATALOG if c["id"] == voice_id), None)
        if not cat:
            raise ValueError(f"Голос '{voice_id}' отсутствует в лицензионно проверенном каталоге.")

        target_dir = self._voice_dir(voice_id)
        target_dir.mkdir(parents=True, exist_ok=True)

        def _download(url: str, dst: Path) -> None:
            tmp = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "reederFB/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dst)

        _download(cat["config_url"], target_dir / "model.onnx.json")
        _download(cat["onnx_url"], target_dir / "model.onnx")

        meta = {
            "id": voice_id,
            "name": cat["name"],
            "gender": cat["gender"],
            "hint": cat["hint"],
            "license": cat["license"],
        }
        (target_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Установлен ONNX-голос '%s' (%s)", voice_id, cat["license"])
        return meta

    def import_custom_voice(
        self,
        *,
        onnx_bytes: bytes,
        config_bytes: bytes,
        name: str,
        gender: str = "male",
    ) -> dict[str, Any]:
        """Импортирует локальную пару файлов .onnx + .onnx.json (например, дообученный голос)."""
        ensure_directories()
        if not onnx_bytes or len(onnx_bytes) < 1024:
            raise ValueError("Файл .onnx пуст или повреждён.")
        try:
            cfg = json.loads(config_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Некорректный JSON-конфиг модели: {exc}") from exc
        if not isinstance(cfg, dict) or not cfg.get("phoneme_id_map"):
            raise ValueError("В файле .onnx.json отсутствует таблица phoneme_id_map (формат Piper VITS).")

        clean_name = (name or "Свой ONNX-голос").strip()[:48]
        slug = _SAFE_VOICE_ID_RE.sub("_", clean_name.lower()).strip("_") or "custom"
        vid = f"custom_{slug[:24]}_{int(time.time()) % 10000}"
        target_dir = self._voice_dir(vid)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "model.onnx").write_bytes(onnx_bytes)
        (target_dir / "model.onnx.json").write_bytes(config_bytes)

        eff_gender = "female" if gender == "female" else "male"
        meta = {
            "id": vid,
            "name": f"{clean_name} (ONNX)",
            "gender": eff_gender,
            "hint": "Импортированный пользовательский ONNX VITS голос.",
            "license": "User",
        }
        (target_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Импортирован пользовательский ONNX-голос '%s' (id=%s)", clean_name, vid)
        return meta

    def delete_voice(self, voice_id: str) -> bool:
        """Удаляет установленный ONNX-голос с диска и выгружает его из памяти."""
        with self._lock:
            if self._loaded_voice_id == voice_id:
                self._session = None
                self._loaded_voice_id = None
                self._voice_cfg = {}
                self._cache.clear()

        target_dir = self._voice_dir(voice_id)
        if not target_dir.exists():
            return False
        for p in target_dir.iterdir():
            try:
                p.unlink()
            except OSError:
                pass
        try:
            target_dir.rmdir()
        except OSError:
            pass
        logger.info("Удалён ONNX-голос '%s'", voice_id)
        return True

    def _ensure_loaded(self, voice_id: str) -> tuple[Any, dict[str, Any]]:
        """Лениво загружает ONNX-сессию выбранного голоса (выгружая предыдущий для экономии RAM)."""
        if self._session is not None and self._loaded_voice_id == voice_id:
            return self._session, self._voice_cfg

        vdir = self._voice_dir(voice_id)
        onnx_path = vdir / "model.onnx"
        cfg_path = vdir / "model.onnx.json"
        if not onnx_path.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(
                f"ONNX-голос '{voice_id}' не установлен. Скачайте его во вкладке «Эквалайзер / Тембр»."
            )

        import onnxruntime as ort

        t0 = time.perf_counter()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # На Windows VITS-модели крайне быстры на CPUExecutionProvider (RTF ~0.04-0.08) без расхода VRAM.
        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._session = session
        self._loaded_voice_id = voice_id
        self._voice_cfg = cfg
        sr = int(cfg.get("audio", {}).get("sample_rate", 22050))
        logger.info("Загружен ONNX VITS голос '%s' (sr=%d Гц) за %.2f с", voice_id, sr, time.perf_counter() - t0)
        return session, cfg

    def _infer_segment(
        self,
        session: Any,
        cfg: dict[str, Any],
        seg_text: str,
        silero_rate: str,
        voice_id: str = "",
    ) -> tuple[np.ndarray, int]:
        """Синтезирует один короткий просодический сегмент в PCM float32."""
        pmap = cfg.get("phoneme_id_map", {})
        is_stock_piper = voice_id in ("ru_RU-dmitri-medium", "ru_RU-denis-medium")
        # Для собственных моделей reederFB (phoneme_type == "reederfb_ru_ipa") отключаем костыли стокового Piper.
        use_legacy_g2p = is_stock_piper or (cfg.get("phoneme_type") != "reederfb_ru_ipa")
        ids = text_to_piper_ids(seg_text, pmap, legacy_piper_hacks=use_legacy_g2p)
        if len(ids) <= 3:
            return np.zeros(0, dtype=np.float32), int(cfg.get("audio", {}).get("sample_rate", 22050))

        inf_cfg = cfg.get("inference", {})
        if is_stock_piper:
            # Для базовых голосов Piper (dmitri/denis) ограничиваем разброс для подавления гортанного «р».
            noise_scale = min(0.45, float(inf_cfg.get("noise_scale", 0.45)))
            noise_w = min(0.30, float(inf_cfg.get("noise_w", 0.30)))
        else:
            # Для собственных обученных голосов уважаем калибровку из model.onnx.json (по умолчанию 0.50 / 0.35).
            noise_scale = max(0.20, min(0.667, float(inf_cfg.get("noise_scale", 0.50))))
            noise_w = max(0.10, min(0.50, float(inf_cfg.get("noise_w", 0.35))))
        base_len_scale = float(inf_cfg.get("length_scale", 1.0))
        length_scale = _rate_to_length_scale(silero_rate, base_len_scale, voice_id)

        input_arr = np.array([ids], dtype=np.int64)
        lengths_arr = np.array([len(ids)], dtype=np.int64)
        scales_arr = np.array([noise_scale, length_scale, noise_w], dtype=np.float32)

        inputs: dict[str, Any] = {
            "input": input_arr,
            "input_lengths": lengths_arr,
            "scales": scales_arr,
        }
        input_names = {i.name for i in session.get_inputs()}
        if "sid" in input_names:
            inputs["sid"] = np.array([0], dtype=np.int64)

        outputs = session.run(None, inputs)
        audio = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        native_sr = int(cfg.get("audio", {}).get("sample_rate", 22050))
        return audio, native_sr

    def synthesize_raw(
        self,
        *,
        text: str,
        speaker: str,
        silero_rate: str = "medium",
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
        """Синтезирует абзац выбранным ONNX-голосом с сохранением наших пауз и интонаций (!/?/…)."""
        clean_text = text.strip()
        if not clean_text:
            return np.zeros(0, dtype=np.float32), requested_sr, 0.0

        voice_id = speaker[5:] if speaker.startswith("onnx:") else speaker
        excl_amt = max(0, min(100, int(intonation_excl_amount)))
        quest_amt = max(0, min(100, int(intonation_quest_amount)))
        norm_contour: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
        if narrative_contour_st and len(narrative_contour_st) == 5:
            norm_contour = tuple(round(max(-1.8, min(1.8, float(v))), 2) for v in narrative_contour_st)
        has_narrative = max(abs(v) for v in norm_contour) >= 0.08

        cache_key = (
            "onnx",
            voice_id,
            clean_text,
            silero_rate,
            int(requested_sr),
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
            session, cfg = self._ensure_loaded(voice_id)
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
            out_sr = int(requested_sr) if requested_sr >= 16000 else 22050

            for idx, seg in enumerate(segments):
                try:
                    seg_wav, native_sr = self._infer_segment(session, cfg, seg.text, silero_rate, voice_id)
                except Exception:
                    logger.exception("Сбой ONNX-инференса для голоса '%s' (сегмент=%r)", voice_id, seg.text[:80])
                    raise
                if seg_wav.size == 0:
                    continue
                seg_wav = _resample_audio(seg_wav, native_sr, out_sr)
                seg_wav = _trim_segment_edges(seg_wav, out_sr)
                if excl_amt > 0 or quest_amt > 0 or has_narrative:
                    seg_wav = apply_segment_intonation(
                        seg_wav,
                        out_sr,
                        seg.intonation,
                        excl_amount=excl_amt,
                        quest_amount=quest_amt,
                        word_count=seg.word_count,
                        reserve_headroom=has_excl,
                        narrative_contour_st=norm_contour if has_narrative else None,
                        role=seg.role,
                        wh_pos_norm=seg.wh_pos_norm,
                        is_standalone=seg.is_standalone,
                    )
                if seg.pause_before_ms > 0 and parts:
                    parts.append(np.zeros(int(out_sr * seg.pause_before_ms / 1000.0), dtype=np.float32))
                parts.append(seg_wav)
                if idx < len(segments) - 1 and seg.pause_after_ms > 0:
                    # Вычитаем ~48 мс уже оставленных краевых полей (22 + 26 мс), чтобы пауза оставалась точной.
                    eff_ms = max(0, seg.pause_after_ms - 48)
                    if eff_ms > 0:
                        parts.append(np.zeros(int(out_sr * eff_ms / 1000.0), dtype=np.float32))

            wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            wav = _enhance_onnx_clarity(wav, out_sr, voice_id)
            elapsed = round(time.perf_counter() - started, 3)

            self._cache[cache_key] = (wav, out_sr)
            while len(self._cache) > self._cache_capacity:
                self._cache.popitem(last=False)
            return wav.copy(), out_sr, elapsed
