"""Автоматический отбор, аудит и выгрузка чтецов художественных аудиокниг из OpenSLR 96 (Russian LibriSpeech / RuLS).

Корпус OpenSLR 96 основан на аудиокнигах LibriVox (Public Domain in the USA / CC0-1.0)
и содержит ~98 часов русской литературной речи без лицензионных ограничений для публичного APK.

Режимы работы:
1. `--list-only`: выводит список чтецов и их книг из метаданных `CHAPTERS_READERS.TXT` / `BOOKS.TXT`.
2. `--audition`: скачивает короткие фразы с буквой 'р' для всех мужских чтецов из `train`,
   сохраняет превью до и после спектрального шумоподавления (`raw` и `clean`) в `training/datasets/ruls_previews/`
   и выводит сравнительную таблицу (SNR, F0, спектральный центроид).
3. `--reader-id <ID> --voice-name <NAME>`: выгружает выбранного диктора в формат LJSpeech
   (`wavs/ + metadata.csv + preview.wav + dataset_license.json`) для дальнейшего прогона через `prepare_dataset.py`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
from collections import defaultdict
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
RULS_CACHE_DIR = DATASETS_DIR / "_ruls_cache"
PREVIEWS_DIR = DATASETS_DIR / "ruls_previews"

HF_META_BASE = "https://huggingface.co/datasets/istupakov/russian_librispeech/resolve/main"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
RULS_TAR_URLS = [
    "https://www.openslr.org/resources/96/ruls_data.tar.gz",
    "https://openslr.elda.org/resources/96/ruls_data.tar.gz",
]

# Опорные смещения в split=train датасета istupakov/russian_librispeech для быстрого поиска чтецов
# (по данным диагностики выборки; при смещении индексации сработает резервный поиск по шагам).
KNOWN_TRAIN_OFFSETS: dict[str, list[int]] = {
    "295": [0, 500],
    "8169": [10000, 30000, 15000],
    "13587": [20000, 22000],
    "8086": [40000, 50000, 45000],
}

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_BAD_TEXT_RE = re.compile(r"[A-Za-z0-9@#%^&*_+=/\\<>\[\]{}|~]")


def _download_text_cached(filename: str) -> Path:
    """Скачивает и кэширует текстовые метаданные OpenSLR 96 из HuggingFace-репозитория."""
    RULS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = RULS_CACHE_DIR / filename
    if dst.is_file() and dst.stat().st_size > 100:
        return dst
    url = f"{HF_META_BASE}/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "reederFB-ruls/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst


def _load_ruls_metadata() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Разбирает CHAPTERS_READERS.TXT и BOOKS.TXT, возвращая сводку по чтецам и названия книг."""
    books_path = _download_text_cached("BOOKS.TXT")
    chapters_path = _download_text_cached("CHAPTERS_READERS.TXT")

    books: dict[str, str] = {}
    for line in books_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        parts = [p.strip() for p in s.split("|")]
        if len(parts) >= 2:
            books[parts[0]] = parts[1]

    readers: dict[str, dict[str, Any]] = {}
    for line in chapters_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        parts = [p.strip() for p in s.split("|")]
        if len(parts) < 7:
            continue
        book_id, _ch_id, _ch_title, rid, rname, gender, subset = parts[:7]
        entry = readers.setdefault(
            rid,
            {
                "reader_id": rid,
                "name": rname,
                "gender": gender.upper(),
                "subsets": set(),
                "book_ids": set(),
                "entries_count": 0,
            },
        )
        entry["subsets"].add(subset.lower())
        entry["book_ids"].add(book_id)
        entry["entries_count"] += 1

    return readers, books


def _slugify(name: str) -> str:
    """Формирует безопасный ASCII-суффикс имени файла из имени чтеца."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "speaker").lower()).strip("_")
    return slug[:28] or "speaker"


def _decode_audio_bytes(raw_bytes: bytes, target_sr: int, ffmpeg_exe: str) -> np.ndarray:
    """Декодирует байты WAV/FLAC/OGG в моно float32 целевой частоты дискретизации."""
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


def _fetch_hf_rows(offset: int, length: int = 40, split: str = "train") -> list[dict[str, Any]]:
    """Запрашивает блок строк из HuggingFace Datasets Server API без скачивания всего корпуса."""
    url = f"{HF_ROWS_API}?dataset=istupakov/russian_librispeech&config=default&split={split}&offset={offset}&length={length}"
    req = urllib.request.Request(url, headers={"User-Agent": "reederFB-ruls/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", []) if isinstance(item, dict) and "row" in item]


def _extract_reader_id_from_filepath(fp: str) -> str:
    """Извлекает LibriVox READER_ID из пути вида `audio/8086/15088/...wav`."""
    parts = (fp or "").replace("\\", "/").split("/")
    for i, part in enumerate(parts):
        if part == "audio" and i + 1 < len(parts):
            return parts[i + 1]
    return ""


def _collect_preview_rows_for_reader(reader_id: str, min_clips: int = 6) -> list[dict[str, Any]]:
    """Находит до min_clips чистых фраз с буквой 'р' для указанного reader_id через Datasets Server."""
    selected: list[dict[str, Any]] = []
    seen_fp: set[str] = set()

    def _try_rows(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            fp = str(row.get("audio_filepath", ""))
            if not fp or fp in seen_fp:
                continue
            if _extract_reader_id_from_filepath(fp) != reader_id:
                continue
            dur = float(row.get("duration") or 0.0)
            txt = str(row.get("text_no_preprocessing") or row.get("text") or "").strip()
            if dur < 3.5 or dur > 9.8:
                continue
            if not txt or _BAD_TEXT_RE.search(txt) or not _CYRILLIC_RE.search(txt):
                continue
            # Для объективной проверки картавости предпочитаем фразы с буквой 'р'.
            if "р" not in txt.lower():
                continue
            aud = row.get("audio")
            if not isinstance(aud, list) or not aud or not aud[0].get("src"):
                continue
            seen_fp.add(fp)
            selected.append(
                {
                    "audio_filepath": fp,
                    "duration": dur,
                    "text": txt,
                    "audio_url": aud[0]["src"],
                    "score": row.get("score"),
                }
            )
            if len(selected) >= min_clips:
                return

    for off in KNOWN_TRAIN_OFFSETS.get(reader_id, []):
        try:
            _try_rows(_fetch_hf_rows(off, length=50, split="train"))
        except Exception:
            pass
        if len(selected) >= min_clips:
            return selected

    # Резервный проход по сетке смещений, если известные офсеты не дали достаточно клипов.
    for off in range(0, 54000, 2000):
        if off in KNOWN_TRAIN_OFFSETS.get(reader_id, []):
            continue
        try:
            rows = _fetch_hf_rows(off, length=40, split="train")
        except Exception:
            continue
        _try_rows(rows)
        if len(selected) >= min_clips:
            break
    return selected


def cmd_list(gender_filter: str) -> None:
    """Выводит таблицу чтецов OpenSLR 96 с указанием их книг и подмножеств."""
    readers, books = _load_ruls_metadata()
    rows = []
    for r in readers.values():
        if gender_filter != "all" and r["gender"] != gender_filter.upper():
            continue
        rows.append(r)
    rows.sort(key=lambda x: ("train" not in x["subsets"], -len(x["book_ids"]), x["name"]))

    print(f"\n=== Чтецы OpenSLR 96 / Russian LibriSpeech (фильтр: {gender_filter}) ===")
    print(f"{'ID':>6} | {'Имя чтеца':<24} | {'Пол':>3} | {'Сплиты':<14} | Книги")
    print("-" * 100)
    for r in rows:
        book_titles = [books.get(bid, bid) for bid in sorted(r["book_ids"])]
        books_str = ", ".join(book_titles[:3])
        if len(book_titles) > 3:
            books_str += f" (+ ещё {len(book_titles) - 3})"
        subsets_str = ",".join(sorted(r["subsets"]))
        print(f"{r['reader_id']:>6} | {r['name']:<24} | {r['gender']:>3} | {subsets_str:<14} | {books_str}")


def cmd_audition(sample_rate: int = 22050, denoise_strength: float = 0.72) -> None:
    """Скачивает короткие превью всех мужских train-чтецов и сравнивает их до/после шумодава."""
    readers, books = _load_ruls_metadata()
    male_train = [
        r for r in readers.values()
        if r["gender"] == "M" and "train" in r["subsets"]
    ]
    male_train.sort(key=lambda x: (-len(x["book_ids"]), int(x["reader_id"])))

    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _get_ffmpeg_exe()
    pause = np.zeros(int(sample_rate * 0.40), dtype=np.float32)

    summary: list[dict[str, Any]] = []
    print(f"\n=== Аудит {len(male_train)} мужских train-чтецов OpenSLR 96 (sr={sample_rate} Гц) ===")

    for r in male_train:
        rid = r["reader_id"]
        rname = r["name"]
        slug = _slugify(rname)
        print(f"\n[Чтец {rid}] {rname} — поиск 6 тестовых фраз с 'р' ...")
        clips = _collect_preview_rows_for_reader(rid, min_clips=6)
        if not clips:
            print(f"  [ПРЕДУПРЕЖДЕНИЕ] Не удалось получить клипы для ID={rid}.")
            continue

        raw_parts: list[np.ndarray] = []
        clean_parts: list[np.ndarray] = []
        snr_before_list: list[float] = []
        snr_after_list: list[float] = []
        f0_list: list[float] = []
        cent_list: list[float] = []
        phrases_info: list[dict[str, Any]] = []

        for cl in clips:
            try:
                req = urllib.request.Request(cl["audio_url"], headers={"User-Agent": "reederFB-ruls/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    audio_bytes = resp.read()
                wav = _decode_audio_bytes(audio_bytes, sample_rate, ffmpeg_exe)
                if wav.size < int(sample_rate * 1.0):
                    continue
                wav_raw, snr_b, _ = _clean_and_normalize_clip(wav, sample_rate, denoise_mode="off")
                wav_clean, _, snr_a = _clean_and_normalize_clip(
                    wav, sample_rate, denoise_mode="spectral", denoise_strength=denoise_strength
                )
                if wav_raw.size == 0 or wav_clean.size == 0:
                    continue
                prof = _extract_voice_profile(wav_clean, sample_rate)
                if prof:
                    f0_list.append(prof["f0_med_hz"])
                    cent_list.append(prof["centroid_hz"])

                raw_parts.extend([wav_raw, pause])
                clean_parts.extend([wav_clean, pause])
                snr_before_list.append(snr_b)
                snr_after_list.append(snr_a)
                phrases_info.append(
                    {
                        "audio_filepath": cl["audio_filepath"],
                        "duration": cl["duration"],
                        "text": cl["text"],
                        "snr_before_db": round(snr_b, 2),
                        "snr_after_db": round(snr_a, 2),
                    }
                )
            except Exception as exc:
                print(f"  Пропуск клипа {cl['audio_filepath']}: {exc}")

        if not raw_parts or not clean_parts:
            print(f"  [ПРЕДУПРЕЖДЕНИЕ] Ни один клип чтеца {rid} не прошёл декодирование.")
            continue

        raw_path = PREVIEWS_DIR / f"ruls_{rid}_{slug}_raw.wav"
        clean_path = PREVIEWS_DIR / f"ruls_{rid}_{slug}_clean.wav"
        _save_wav16(raw_path, np.concatenate(raw_parts), sample_rate)
        _save_wav16(clean_path, np.concatenate(clean_parts), sample_rate)

        med_snr_b = round(float(np.median(snr_before_list)), 1)
        med_snr_a = round(float(np.median(snr_after_list)), 1)
        med_f0 = round(float(np.median(f0_list)), 1) if f0_list else 0.0
        med_cent = round(float(np.median(cent_list)), 0) if cent_list else 0.0
        book_titles = [books.get(bid, bid) for bid in sorted(r["book_ids"])]

        item = {
            "reader_id": rid,
            "name": rname,
            "books": book_titles,
            "clips_used": len(phrases_info),
            "median_f0_hz": med_f0,
            "median_centroid_hz": med_cent,
            "snr_before_db": med_snr_b,
            "snr_after_db": med_snr_a,
            "raw_wav": str(raw_path),
            "clean_wav": str(clean_path),
            "phrases": phrases_info,
        }
        summary.append(item)
        print(
            f"  Готово: {len(phrases_info)} клипов | F0={med_f0} Гц | Центроид={med_cent:.0f} Гц | "
            f"SNR={med_snr_b:.1f} -> {med_snr_a:.1f} дБ\n"
            f"  RAW:   {raw_path}\n"
            f"  CLEAN: {clean_path}"
        )

    summary_path = PREVIEWS_DIR / "previews_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Сводная таблица мужских чтецов OpenSLR 96 ===")
    print(f"{'ID':>6} | {'Чтец':<18} | {'Книг':>4} | {'F0 Гц':>6} | {'Центр.':>6} | {'SNR до->после':<15} | Файл CLEAN")
    print("-" * 100)
    for item in summary:
        snr_str = f"{item['snr_before_db']:.1f} -> {item['snr_after_db']:.1f} дБ"
        print(
            f"{item['reader_id']:>6} | {item['name']:<18} | {len(item['books']):>4} | "
            f"{item['median_f0_hz']:>6.1f} | {item['median_centroid_hz']:>6.0f} | {snr_str:<15} | {Path(item['clean_wav']).name}"
        )
    print(f"\nСводка сохранена в: {summary_path}")


def _write_license_and_preview(
    out_dir: Path,
    reader_id: str,
    reader_name: str,
    books: list[str],
    saved_wavs: list[Path],
    sample_rate: int,
    total_sec: float,
) -> None:
    """Создаёт dataset_license.json и preview.wav из равномерно выбранных клипов диктора."""
    lic_payload = {
        "source": "OpenSLR 96 — Russian LibriSpeech (RuLS)",
        "url": "https://www.openslr.org/96/",
        "license": "CC0-1.0 / Public Domain in the USA (LibriVox)",
        "reader_id": reader_id,
        "reader_name": reader_name,
        "books": books,
        "clips_count": len(saved_wavs),
        "total_minutes": round(total_sec / 60.0, 2),
        "sample_rate": sample_rate,
        "commercial_apk_allowed": True,
    }
    (out_dir / "dataset_license.json").write_text(
        json.dumps(lic_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if saved_wavs:
        import soundfile as sf

        step = max(1, len(saved_wavs) // 8)
        picked = [saved_wavs[i] for i in range(0, len(saved_wavs), step)][:8]
        pause = np.zeros(int(sample_rate * 0.35), dtype=np.float32)
        parts: list[np.ndarray] = []
        for wp in picked:
            data, sr = sf.read(str(wp), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1, dtype=np.float32)
            parts.extend([data.astype(np.float32), pause])
        if parts:
            _save_wav16(out_dir / "preview.wav", np.concatenate(parts), sample_rate)


def _fetch_reader_from_tar_stream(
    reader_id: str,
    out_dir: Path,
    sample_rate: int,
    max_hours: float,
    min_score: float,
) -> tuple[list[tuple[str, str]], list[Path], float]:
    """Потоково извлекает манифест и WAV-клипы выбранного чтеца из ruls_data.tar.gz без сохранения всего архива."""
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _get_ffmpeg_exe()

    prefix_audio = f"train/audio/{reader_id}/"
    alt_prefix_audio = f"./train/audio/{reader_id}/"
    manifest_map: dict[str, dict[str, Any]] = {}
    saved_entries: list[tuple[str, str]] = []
    saved_wavs: list[Path] = []
    total_sec = 0.0
    max_sec = max_hours * 3600.0
    clip_counter = 0

    last_err: Exception | None = None
    for tar_url in RULS_TAR_URLS:
        try:
            print(f"[Поток OpenSLR 96] Подключение к {tar_url} (извлечение только reader_id={reader_id}) ...")
            req = urllib.request.Request(tar_url, headers={"User-Agent": "reederFB-ruls/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        mname = member.name.lstrip("./")
                        if mname == "train/manifest.json":
                            fobj = tf.extractfile(member)
                            if fobj is not None:
                                for raw_ln in fobj:
                                    ln = raw_ln.decode("utf-8", errors="replace").strip()
                                    if not ln:
                                        continue
                                    rec = json.loads(ln)
                                    fp = str(rec.get("audio_filepath", "")).lstrip("./")
                                    if _extract_reader_id_from_filepath(fp) == reader_id:
                                        manifest_map[f"train/{fp}" if not fp.startswith("train/") else fp] = rec
                                print(f"  [Манифест] Найдено {len(manifest_map)} записей для reader_id={reader_id}.")
                            continue

                        if not (member.name.startswith(prefix_audio) or member.name.startswith(alt_prefix_audio)):
                            continue

                        if total_sec >= max_sec:
                            print(f"  Достигнут лимит --max-hours={max_hours:.1f} ч, останавливаем чтение потока.")
                            return saved_entries, saved_wavs, total_sec

                        rec = manifest_map.get(mname)
                        if rec is not None:
                            score = rec.get("score")
                            if score is not None and float(score) < min_score:
                                continue
                            txt = str(rec.get("text_no_preprocessing") or rec.get("text") or "").strip()
                        else:
                            txt = ""

                        if not txt or _BAD_TEXT_RE.search(txt) or not _CYRILLIC_RE.search(txt):
                            continue

                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw_bytes = fobj.read()
                        wav = _decode_audio_bytes(raw_bytes, sample_rate, ffmpeg_exe)
                        dur = float(wav.size) / float(sample_rate)
                        if dur < 1.2 or dur > 11.5:
                            continue

                        clip_counter += 1
                        cid = f"clip_{clip_counter:05d}"
                        dst_wav = wavs_dir / f"{cid}.wav"
                        _save_wav16(dst_wav, wav, sample_rate)
                        saved_entries.append((cid, txt))
                        saved_wavs.append(dst_wav)
                        total_sec += dur

                        if clip_counter % 200 == 0:
                            print(f"  Извлечено {clip_counter} клипов ({total_sec / 60.0:.1f} мин) ...", flush=True)
            return saved_entries, saved_wavs, total_sec
        except Exception as exc:
            last_err = exc
            print(f"  [ПРЕДУПРЕЖДЕНИЕ] Ошибка потока {tar_url}: {exc}")

    if last_err is not None and not saved_entries:
        raise last_err
    return saved_entries, saved_wavs, total_sec


def cmd_download_reader(
    reader_id: str,
    voice_name: str,
    sample_rate: int,
    max_hours: float,
    min_score: float,
) -> None:
    """Выгружает выбранного чтеца OpenSLR 96 в LJSpeech-папку training/datasets/<voice_name>/."""
    readers, books = _load_ruls_metadata()
    if reader_id not in readers:
        raise ValueError(f"Чтец с ID='{reader_id}' не найден в CHAPTERS_READERS.TXT.")
    rinfo = readers[reader_id]
    if "train" not in rinfo["subsets"]:
        raise ValueError(
            f"У чтеца {reader_id} ({rinfo['name']}) нет записей в split=train (доступно: {sorted(rinfo['subsets'])})."
        )

    out_dir = DATASETS_DIR / voice_name
    out_dir.mkdir(parents=True, exist_ok=True)
    book_titles = [books.get(bid, bid) for bid in sorted(rinfo["book_ids"])]

    print(
        f"\n=== Выгрузка чтеца OpenSLR 96: ID={reader_id} ({rinfo['name']}) -> {out_dir} ===\n"
        f"  Книги: {', '.join(book_titles[:4])}\n"
        f"  Лимит: {max_hours:.1f} ч, целевая частота: {sample_rate} Гц"
    )

    entries, saved_wavs, total_sec = _fetch_reader_from_tar_stream(
        reader_id=reader_id,
        out_dir=out_dir,
        sample_rate=sample_rate,
        max_hours=max_hours,
        min_score=min_score,
    )
    if not entries:
        raise RuntimeError(f"Не удалось извлечь ни одного валидного клипа для reader_id={reader_id}.")

    meta_lines = [f"{cid}|{txt}|{txt}" for cid, txt in entries]
    (out_dir / "metadata.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    _write_license_and_preview(out_dir, reader_id, rinfo["name"], book_titles, saved_wavs, sample_rate, total_sec)

    print(
        f"\n[Готово] Выгружен датасет {voice_name}: {len(entries)} клипов ({total_sec / 60.0:.1f} мин).\n"
        f"  metadata.csv: {out_dir / 'metadata.csv'}\n"
        f"  preview.wav:  {out_dir / 'preview.wav'}\n"
        f"  Следующий шаг: python training/prepare_dataset.py --ljspeech {out_dir} "
        f"--output-dir {DATASETS_DIR / f'{voice_name}_prepared_{sample_rate}'} --voice-name {voice_name} --sample-rate {sample_rate}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Отбор, аудит и выгрузка художественных чтецов из OpenSLR 96 (Russian LibriSpeech, Public Domain)."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--list-only", action="store_true", help="Показать список чтецов OpenSLR 96.")
    mode_group.add_argument("--audition", action="store_true", help="Скачать превью всех мужских train-чтецов.")
    mode_group.add_argument("--reader-id", help="LibriVox READER_ID для полной выгрузки в LJSpeech.")

    parser.add_argument("--gender", choices=["M", "F", "all"], default="M", help="Фильтр пола для --list-only.")
    parser.add_argument("--voice-name", default="ruls_male_v1", help="Имя выходного датасета в training/datasets/.")
    parser.add_argument("--sample-rate", type=int, choices=[22050, 44100, 48000], default=22050, help="Целевая частота.")
    parser.add_argument("--max-hours", type=float, default=4.0, help="Максимум часов речи при выгрузке (по умолчанию 4.0).")
    parser.add_argument("--min-score", type=float, default=-0.5, help="Минимальный ASR-score клипа из RuLS (по умолчанию -0.5).")
    parser.add_argument("--denoise-strength", type=float, default=0.72, help="Сила шумодава для превью (по умолчанию 0.72).")
    args = parser.parse_args()

    if args.list_only:
        cmd_list(args.gender)
    elif args.audition:
        cmd_audition(sample_rate=args.sample_rate, denoise_strength=args.denoise_strength)
    else:
        cmd_download_reader(
            reader_id=args.reader_id.strip(),
            voice_name=args.voice_name.strip(),
            sample_rate=args.sample_rate,
            max_hours=args.max_hours,
            min_score=args.min_score,
        )


if __name__ == "__main__":
    main()
