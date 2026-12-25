"""Отбор, аудит и выгрузка студийных мужских голосов из открытого MIT-корпуса TeraTTS/webinars.

Источник: `TeraTTS/webinars` (`ZeroAgency/shkolkovo-bobr.video-webinars-audio`, лицензия `MIT`,
48 000 Гц FLAC, 313 655 сегментов). Подходит для публичного и коммерческого Android APK
при сохранении уведомления `LICENSE`/`NOTICE` (`Shkolkovo.online / bobr.video`).

Режимы работы:
1. `--audition`: опрашивает равномерную сетку смещений через HuggingFace Datasets Server,
   отбирает уникальных мужских дикторов (`75 <= F0 <= max_f0`, высокий SNR),
   сохраняет превью до и после спектрального шумоподавления в `training/datasets/webinars_previews/`.
2. `--recording-ids <ID1,ID2,...> --voice-name <NAME>`: быстро выгружает все сегменты
   выбранных записей (сканируя блок вокруг известного offset из `previews_summary.json` или `offset:id`)
   в сырой каталог `training/datasets/<NAME>_raw/` для нарезки через `prepare_dataset.py --raw-audio`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.prepare_dataset import (
    _clean_and_normalize_clip,
    _extract_voice_profile,
    _get_ffmpeg_exe,
    _save_wav16,
)

TRAINING_DIR = PROJECT_ROOT / "training"
DATASETS_DIR = TRAINING_DIR / "datasets"
PREVIEWS_DIR = DATASETS_DIR / "webinars_previews"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
TOTAL_TRAIN_ROWS = 313655


def _decode_audio_bytes(raw_bytes: bytes, target_sr: int, ffmpeg_exe: str) -> np.ndarray:
    """Декодирует аудио-байты (FLAC/WAV/MP3/OGG) в моно float32 целевой частоты."""
    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        if sr != target_sr and data.size > 0:
            from scipy.signal import resample_poly

            g = math.gcd(int(sr), int(target_sr))
            data = resample_poly(data.astype(np.float64), target_sr // g, sr // g).astype(np.float32)
        return data.astype(np.float32, copy=False)
    except Exception:
        pass

    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _fetch_rows(offset: int, length: int = 2) -> list[dict[str, Any]]:
    """Запрашивает блок строк из TeraTTS/webinars через HuggingFace Datasets Server API."""
    safe_off = max(0, min(TOTAL_TRAIN_ROWS - 1, int(offset)))
    url = (
        f"{HF_ROWS_API}?dataset=TeraTTS/webinars&config=default&split=train"
        f"&offset={safe_off}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "reederFB-webinars/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [
        {"row_idx": int(it.get("row_idx", safe_off)), **it["row"]}
        for it in payload.get("rows", [])
        if isinstance(it, dict) and isinstance(it.get("row"), dict)
    ]


def _is_clean_russian_text(text: str) -> bool:
    """Проверяет, что расшифровка содержит не менее 70% кириллических букв и пригодна для русского TTS."""
    letters = [ch for ch in (text or "") if ch.isalpha()]
    if len(letters) < 12:
        return False
    ru_cnt = sum(1 for ch in letters if ("а" <= ch.lower() <= "я") or ch.lower() == "ё")
    return (ru_cnt / float(len(letters))) >= 0.70


def cmd_audition(
    *,
    target_speakers: int = 8,
    max_f0: float = 155.0,
    min_snr: float = 22.0,
    sample_rate: int = 22050,
    denoise_strength: float = 0.72,
) -> None:
    """Находит и сохраняет превью уникальных мужских дикторов из TeraTTS/webinars."""
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _get_ffmpeg_exe()

    # Равномерная сетка из ~28 смещений по всему корпусу (~313 тыс. сегментов).
    step = 11000
    offsets = list(range(1500, 305000, step))
    seen_rec_ids: set[str] = set()
    accepted_profiles: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []

    print(
        f"\n=== Аудит мужских голосов TeraTTS/webinars (MIT, цель={target_speakers}, "
        f"F0<= {max_f0:.0f} Гц, SNR>={min_snr:.0f} дБ, sr={sample_rate} Гц) ==="
    )

    for off in offsets:
        if len(summary) >= target_speakers:
            break
        try:
            rows = _fetch_rows(off, length=2)
        except Exception as exc:
            print(f"  [offset={off}] Ошибка API: {exc}")
            continue

        for row in rows:
            if len(summary) >= target_speakers:
                break
            rec_id = str(row.get("recording_id") or "").strip()
            if not rec_id or rec_id in seen_rec_ids:
                continue
            seen_rec_ids.add(rec_id)

            txt = str(row.get("text") or "").strip()
            if not _is_clean_russian_text(txt):
                continue

            aud = row.get("audio")
            if not isinstance(aud, list) or not aud or not aud[0].get("src"):
                continue

            try:
                req = urllib.request.Request(aud[0]["src"], headers={"User-Agent": "reederFB-webinars/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw_bytes = resp.read()
                wav = _decode_audio_bytes(raw_bytes, sample_rate, ffmpeg_exe)
            except Exception as exc:
                print(f"  [rec={rec_id[:8]}] Ошибка скачивания/декодирования: {exc}")
                continue

            # Ограничиваем превью первыми 22 секундами для быстрого прослушивания и стабильной оценки F0.
            max_samples = int(sample_rate * 22.0)
            if wav.size > max_samples:
                wav = wav[:max_samples].copy()
            if wav.size < int(sample_rate * 3.0):
                continue

            wav_raw, snr_b, _ = _clean_and_normalize_clip(wav, sample_rate, denoise_mode="off")
            wav_clean, _, snr_a = _clean_and_normalize_clip(
                wav, sample_rate, denoise_mode="spectral", denoise_strength=denoise_strength
            )
            if wav_raw.size == 0 or wav_clean.size == 0:
                continue
            if snr_a < min_snr:
                continue

            prof = _extract_voice_profile(wav_clean, sample_rate)
            if prof is None:
                continue
            f0_hz = float(prof["f0_med_hz"])
            if not (75.0 <= f0_hz <= max_f0):
                print(f"  [пропуск {rec_id[:8]}] F0={f0_hz:.1f} Гц (вне мужского диапазона 75..{max_f0:.0f})")
                continue

            # Дедупликация: пропускаем того же преподавателя из другого вебинара.
            is_dup = False
            for prev in accepted_profiles:
                cos_sim = float(np.dot(prof["spec_vec"], prev["spec_vec"]))
                if cos_sim > 0.94 and abs(f0_hz - prev["f0_med_hz"]) < 12.0:
                    print(
                        f"  [дубль {rec_id[:8]}] похож на уже отобранного (cos={cos_sim:.3f}, "
                        f"F0={f0_hz:.1f} vs {prev['f0_med_hz']:.1f})"
                    )
                    is_dup = True
                    break
            if is_dup:
                continue

            rank = len(summary) + 1
            rec8 = rec_id[:8]
            raw_path = PREVIEWS_DIR / f"webinar_{rank:02d}_{rec8}_raw.wav"
            clean_path = PREVIEWS_DIR / f"webinar_{rank:02d}_{rec8}_clean.wav"
            _save_wav16(raw_path, wav_raw, sample_rate)
            _save_wav16(clean_path, wav_clean, sample_rate)

            accepted_profiles.append(prof)
            item = {
                "rank": rank,
                "recording_id": rec_id,
                "rec8": rec8,
                "offset": int(row.get("row_idx", off)),
                "median_f0_hz": round(f0_hz, 1),
                "median_centroid_hz": round(float(prof["centroid_hz"]), 0),
                "snr_before_db": round(snr_b, 1),
                "snr_after_db": round(snr_a, 1),
                "text_sample": txt[:180],
                "raw_wav": str(raw_path),
                "clean_wav": str(clean_path),
            }
            summary.append(item)
            print(
                f"  [#{rank:02d} rec={rec8} off={item['offset']}] F0={f0_hz:.1f} Гц | "
                f"Центр={item['median_centroid_hz']:.0f} Гц | SNR={snr_b:.1f} -> {snr_a:.1f} дБ\n"
                f"       Текст: {txt[:90]}"
            )

    summary_path = PREVIEWS_DIR / "previews_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Сводка уникальных мужских голосов TeraTTS/webinars (MIT) ===")
    print(f"{'#':>2} | {'rec8':<8} | {'Offset':>6} | {'F0 Гц':>6} | {'Центр.':>6} | {'SNR до->после':<15} | Файл CLEAN")
    print("-" * 96)
    for it in summary:
        snr_s = f"{it['snr_before_db']:.1f} -> {it['snr_after_db']:.1f} дБ"
        print(
            f"{it['rank']:>2} | {it['rec8']:<8} | {it['offset']:>6} | {it['median_f0_hz']:>6.1f} | "
            f"{it['median_centroid_hz']:>6.0f} | {snr_s:<15} | {Path(it['clean_wav']).name}"
        )
    print(f"\nСводка сохранена в: {summary_path}")


def _resolve_recording_targets(specs: list[str]) -> list[tuple[int, str]]:
    """Преобразует список `offset:recording_id`, полных UUID или коротких rec8 в пары `(offset, recording_id)`."""
    summary_path = PREVIEWS_DIR / "previews_summary.json"
    summary_items: list[dict[str, Any]] = []
    if summary_path.is_file():
        try:
            summary_items = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_items = []

    resolved: list[tuple[int, str]] = []
    for raw_spec in specs:
        s = raw_spec.strip()
        if not s:
            continue
        if ":" in s:
            off_str, rec_part = s.split(":", 1)
            resolved.append((int(off_str), rec_part.strip()))
            continue
        # Ищем точное совпадение recording_id или префикса rec8 в кэше previews_summary.json.
        hit = next(
            (
                it for it in summary_items
                if it.get("recording_id") == s or str(it.get("recording_id", "")).startswith(s)
            ),
            None,
        )
        if hit is None:
            raise ValueError(
                f"Не найден offset для '{s}' в {summary_path}. Передайте явно в формате `offset:recording_id`."
            )
        resolved.append((int(hit["offset"]), str(hit["recording_id"])))
    return resolved


def _load_shard_matching_rows(shard_idx: int, rec_id: str) -> list[dict[str, Any]]:
    """Скачивает один Parquet-шард TeraTTS/webinars и извлекает строки нужного recording_id."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    shard_name = f"data/train-{shard_idx:05d}-of-00965.parquet"
    local_pq = hf_hub_download("TeraTTS/webinars", shard_name, repo_type="dataset")
    table = pq.read_table(
        local_pq,
        columns=["id", "recording_id", "start_seconds", "duration", "text", "audio"],
    )
    rec_col = table["recording_id"].to_pylist()
    match_indices = [i for i, val in enumerate(rec_col) if str(val or "").startswith(rec_id)]
    if not match_indices:
        return []
    sub = table.take(match_indices)
    return sub.to_pylist()


def _find_and_collect_parquet_rows(base_off: int, rec_id: str) -> list[dict[str, Any]]:
    """Находит стартовый Parquet-шард по оценке offset и собирает все смежные шарды с rec_id."""
    est = max(0, min(964, int(round(base_off * 965 / float(TOTAL_TRAIN_ROWS)))))
    probe_order = [est]
    for delta in range(1, 6):
        if est - delta >= 0:
            probe_order.append(est - delta)
        if est + delta < 965:
            probe_order.append(est + delta)

    anchor_idx = -1
    by_shard: dict[int, list[dict[str, Any]]] = {}
    for idx in probe_order:
        print(f"  [Поиск шарда] проверка train-{idx:05d}-of-00965.parquet ...", flush=True)
        matched = _load_shard_matching_rows(idx, rec_id)
        if matched:
            anchor_idx = idx
            by_shard[idx] = matched
            print(f"  [Найден] шард #{idx:05d}: {len(matched)} сегментов.", flush=True)
            break

    if anchor_idx < 0:
        return []

    # Расширяем поиск влево по смежным шардам, пока встречаются строки этой записи.
    left = anchor_idx - 1
    while left >= 0:
        print(f"  [Чтение влево] шард #{left:05d} ...", flush=True)
        matched = _load_shard_matching_rows(left, rec_id)
        if not matched:
            break
        by_shard[left] = matched
        print(f"    +{len(matched)} сегментов.", flush=True)
        left -= 1

    # Расширяем поиск вправо по смежным шардам, пока встречаются строки этой записи.
    right = anchor_idx + 1
    while right < 965:
        print(f"  [Чтение вправо] шард #{right:05d} ...", flush=True)
        matched = _load_shard_matching_rows(right, rec_id)
        if not matched:
            break
        by_shard[right] = matched
        print(f"    +{len(matched)} сегментов.", flush=True)
        right += 1

    all_rows: list[dict[str, Any]] = []
    for idx in sorted(by_shard.keys()):
        all_rows.extend(by_shard[idx])
    return all_rows


def cmd_download_recordings(
    *,
    recording_specs: list[str],
    voice_name: str,
    max_hours: float = 2.0,
    target_sr: int = 48000,
) -> None:
    """Выгружает все сегменты указанных вебинаров из Parquet-шардов в `training/datasets/<voice_name>_raw/`."""
    targets = _resolve_recording_targets(recording_specs)
    out_dir = DATASETS_DIR / f"{voice_name}_raw"
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _get_ffmpeg_exe()

    max_sec = max_hours * 3600.0
    total_sec = 0.0
    saved_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for base_off, rec_id in targets:
        if total_sec >= max_sec:
            break
        print(f"\n[Выгрузка Parquet] recording_id={rec_id} (ориентир offset={base_off}) ...", flush=True)
        collected_rows = _find_and_collect_parquet_rows(base_off, rec_id)

        unique_rows: list[dict[str, Any]] = []
        for r in collected_rows:
            uid = str(r.get("id") or f"{r.get('recording_id')}_{r.get('start_seconds')}")
            if uid in seen_ids:
                continue
            seen_ids.add(uid)
            unique_rows.append(r)
        unique_rows.sort(key=lambda r: float(r.get("start_seconds") or 0.0))

        print(f"  Всего уникальных сегментов для {rec_id[:8]}: {len(unique_rows)}.", flush=True)
        for r in unique_rows:
            if total_sec >= max_sec:
                break
            aud = r.get("audio")
            raw_bytes: bytes | None = None
            if isinstance(aud, dict):
                raw_bytes = aud.get("bytes")
            elif isinstance(aud, list) and aud and isinstance(aud[0], dict):
                raw_bytes = aud[0].get("bytes")
            if not raw_bytes:
                continue
            try:
                wav = _decode_audio_bytes(raw_bytes, target_sr, ffmpeg_exe)
                dur = float(wav.size) / float(target_sr)
                if dur < 1.0:
                    continue
                idx = len(saved_entries) + 1
                cid = f"seg_{idx:05d}"
                _save_wav16(wavs_dir / f"{cid}.wav", wav, target_sr)
                saved_entries.append(
                    {
                        "id": cid,
                        "recording_id": str(r.get("recording_id") or rec_id),
                        "start_seconds": float(r.get("start_seconds") or 0.0),
                        "duration": round(dur, 3),
                        "text": str(r.get("text") or "").strip(),
                    }
                )
                total_sec += dur
            except Exception as exc:
                print(f"  Пропуск сегмента {r.get('id')}: {exc}")

    if saved_entries:
        meta_lines = [json.dumps(e, ensure_ascii=False) for e in saved_entries]
        (out_dir / "segments_meta.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    lic_payload = {
        "source": "TeraTTS/webinars (ZeroAgency/shkolkovo-bobr.video-webinars-audio)",
        "url": "https://huggingface.co/datasets/TeraTTS/webinars",
        "license": "MIT",
        "attribution": "Shkolkovo.online / bobr.video / TeraTTS",
        "recording_ids": [t[1] for t in targets],
        "segments_count": len(saved_entries),
        "total_minutes": round(total_sec / 60.0, 2),
        "sample_rate": target_sr,
        "commercial_apk_allowed": True,
    }
    (out_dir / "dataset_license.json").write_text(
        json.dumps(lic_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\n[Готово] Выгружено {len(saved_entries)} сегментов ({total_sec / 60.0:.1f} мин, {target_sr} Гц) в {out_dir}.\n"
        f"  Далее запустите prepare_dataset.py --raw-audio {wavs_dir} --output-dir {DATASETS_DIR / f'{voice_name}_prepared_22050'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Поиск и выгрузка студийных мужских голосов из MIT-корпуса TeraTTS/webinars (48 кГц)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audition", action="store_true", help="Собрать превью уникальных мужских дикторов.")
    mode.add_argument(
        "--recording-ids",
        help="Список recording_id (или rec8 / offset:recording_id через запятую) для полной выгрузки.",
    )
    parser.add_argument("--target-speakers", type=int, default=8, help="Сколько уникальных дикторов отобрать (по умолчанию 8).")
    parser.add_argument("--max-f0", type=float, default=155.0, help="Максимальный мужской F0 в Гц (по умолчанию 155.0).")
    parser.add_argument("--min-snr", type=float, default=22.0, help="Минимальный SNR после очистки в дБ (по умолчанию 22.0).")
    parser.add_argument("--sample-rate", type=int, default=22050, help="Частота для превью (по умолчанию 22050).")
    parser.add_argument("--denoise-strength", type=float, default=0.72, help="Сила шумодава для превью (по умолчанию 0.72).")
    parser.add_argument("--voice-name", default="webinar_male_v1", help="Имя датасета при выгрузке.")
    parser.add_argument("--max-hours", type=float, default=2.0, help="Лимит часов при выгрузке (по умолчанию 2.0).")
    args = parser.parse_args()

    if args.audition:
        cmd_audition(
            target_speakers=args.target_speakers,
            max_f0=args.max_f0,
            min_snr=args.min_snr,
            sample_rate=args.sample_rate,
            denoise_strength=args.denoise_strength,
        )
    else:
        specs = [x.strip() for x in args.recording_ids.split(",") if x.strip()]
        cmd_download_recordings(
            recording_specs=specs,
            voice_name=args.voice_name,
            max_hours=args.max_hours,
        )


if __name__ == "__main__":
    main()
