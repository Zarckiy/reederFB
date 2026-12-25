"""Автоматический отбор лучшего русского диктора из открытого CC0-1.0 корпуса Common Voice 22.0.

Скачивает метаданные (`transcript/ru/{train,dev,test}.tsv`) из `fsicoli/common_voice_22_0`
(лицензия CC0-1.0 Public Domain — 100% безопасно для публичного APK), находит топ мужских
дикторов с максимальным числом чистых русских записей, оценивает качество микрофона
(SNR, уровень шума тишины, энергия полосы чёткости 3-8 кГц), сохраняет превью
`preview_speaker_<rank>.wav` для прослушивания и выгружает выбранного диктора в формат
LJSpeech (`wavs/ + metadata.csv + dataset_license.json`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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

# Корень проекта reederFB для импорта общих модулей при необходимости.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_ROOT / "training"
DATASETS_DIR = TRAINING_DIR / "datasets"
META_CACHE_DIR = DATASETS_DIR / "_cv22_cache"

CV_BASE_URL = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/main"
SPLITS_INFO = {
    "train": ("transcript/ru/train.tsv", "audio/ru/train/ru_train_0.tar"),
    "dev": ("transcript/ru/dev.tsv", "audio/ru/dev/ru_dev_0.tar"),
    "test": ("transcript/ru/test.tsv", "audio/ru/test/ru_test_0.tar"),
}

# Разрешаем только чистый русский текст без латиницы, сложных формул и лишних спецсимволов.
_BAD_TEXT_RE = re.compile(r"[A-Za-z0-9@#%^&*_+=/\\<>\[\]{}|~]")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_MALE_GENDERS = {"male", "male_masculine"}
_FEMALE_GENDERS = {"female", "female_feminine"}


def _get_ffmpeg_exe() -> str:
    """Возвращает путь к ffmpeg (из imageio-ffmpeg или системного PATH)."""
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
    raise RuntimeError(
        "Не найден ffmpeg для декодирования MP3. Установите imageio-ffmpeg (pip install imageio-ffmpeg)."
    )


def _download_file(url: str, dst: Path, label: str) -> Path:
    """Надёжно скачивает файл с отображением прогресса и атомарным переименованием."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst

    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "reederFB-trainer/1.0"})
    started = time.time()
    downloaded = 0
    print(f"[Загрузка] {label} -> {dst.name} ...")
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        last_print = 0.0
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_print >= 1.5:
                mb = downloaded / (1024 * 1024)
                if total > 0:
                    pct = 100.0 * downloaded / total
                    tot_mb = total / (1024 * 1024)
                    print(f"  {mb:6.1f} / {tot_mb:6.1f} МБ ({pct:5.1f}%)", flush=True)
                else:
                    print(f"  {mb:6.1f} МБ...", flush=True)
                last_print = now
    tmp.replace(dst)
    elapsed = max(0.1, time.time() - started)
    print(
        f"[Готово] {dst.name}: {downloaded / (1024 * 1024):.1f} МБ за {elapsed:.1f} с."
    )
    return dst


def _decode_mp3_bytes_to_float(mp3_bytes: bytes, target_sr: int, ffmpeg_exe: str) -> np.ndarray:
    """Декодирует MP3-байты в моно float32 заданной частоты дискретизации через ffmpeg."""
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
        input=mp3_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _save_wav16(path: Path, wav: np.ndarray, sr: int) -> None:
    """Сохраняет моно float32-сигнал в 16-битный PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _measure_clip_quality(wav: np.ndarray, sr: int) -> dict[str, float]:
    """Оценивает акустическую чистоту клипа: SNR (дБ), клиппинг и ясность полосы 3-8 кГц."""
    if wav.size < int(sr * 0.8):
        return {"dur": 0.0, "snr_db": -99.0, "clarity_db": -99.0, "clip_ratio": 1.0}

    dur = float(wav.size) / float(sr)
    # Делим на окна по 25 мс для оценки активной речи (90-й перцентиль) и шума (10-й перцентиль).
    win = max(64, int(sr * 0.025))
    n_frames = wav.size // win
    if n_frames < 8:
        return {"dur": dur, "snr_db": -99.0, "clarity_db": -99.0, "clip_ratio": 1.0}
    frames = wav[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_rms = float(np.percentile(frame_rms, 90))
    noise_rms = float(np.percentile(frame_rms, 10))
    snr_db = 20.0 * float(np.log10((speech_rms + 1e-7) / (noise_rms + 1e-7)))

    # Оцениваем относительную ясность полосы согласных (3-8 кГц к базовой полосе 300-3000 Гц).
    fft = np.abs(np.fft.rfft(wav))
    freqs = np.fft.rfftfreq(wav.size, 1.0 / float(sr))
    base_e = float(np.mean(fft[(freqs >= 300) & (freqs < 3000)] ** 2)) + 1e-12
    hi_e = float(np.mean(fft[(freqs >= 3000) & (freqs < min(8000, sr * 0.45))] ** 2)) + 1e-12
    clarity_db = 10.0 * float(np.log10(hi_e / base_e))

    clip_ratio = float(np.mean(np.abs(wav) >= 0.985))
    return {
        "dur": dur,
        "snr_db": snr_db,
        "clarity_db": clarity_db,
        "clip_ratio": clip_ratio,
    }


def _load_candidates(splits: list[str], gender_filter: str) -> dict[str, list[dict[str, Any]]]:
    """Загружает TSV-метаданные выбранных сплитов и группирует чистые клипы по client_id."""
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sp in splits:
        tsv_rel, _ = SPLITS_INFO[sp]
        tsv_path = _download_file(f"{CV_BASE_URL}/{tsv_rel}", META_CACHE_DIR / f"{sp}.tsv", f"Метаданные {sp}.tsv")

        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                cid = (row.get("client_id") or "").strip()
                rel_path = (row.get("path") or "").strip()
                sent = (row.get("sentence") or "").strip()
                gender = (row.get("gender") or "").strip().lower()
                try:
                    up_v = int(row.get("up_votes") or 0)
                    down_v = int(row.get("down_votes") or 0)
                except ValueError:
                    up_v, down_v = 0, 1

                if not cid or not rel_path or not sent:
                    continue
                if down_v > 0:
                    continue
                if gender_filter == "male" and gender not in _MALE_GENDERS:
                    continue
                if gender_filter == "female" and gender not in _FEMALE_GENDERS:
                    continue
                if len(sent) < 12 or len(sent) > 190:
                    continue
                if _BAD_TEXT_RE.search(sent) or len(_CYRILLIC_RE.findall(sent)) < 8:
                    continue

                by_speaker[cid].append(
                    {
                        "split": sp,
                        "path": rel_path,
                        "sentence": re.sub(r"\s+", " ", sent).strip(),
                        "gender": gender or "unknown",
                        "up_votes": up_v,
                    }
                )
    return by_speaker


def _rank_speakers(by_speaker: dict[str, list[dict[str, Any]]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Сортирует дикторов по убыванию числа валидных клипов."""
    ranked = sorted(by_speaker.items(), key=lambda kv: len(kv[1]), reverse=True)
    return ranked


def _extract_speaker_clips(
    ranked: list[tuple[str, list[dict[str, Any]]]],
    speaker_indices: list[int],
    splits: list[str],
    target_sr: int,
    max_clips: int,
    ffmpeg_exe: str,
) -> dict[int, list[tuple[dict[str, Any], np.ndarray, dict[str, float]]]]:
    """Извлекает и декодирует клипы только нужных дикторов за один проход по tar-архивам."""
    # Составляем карту filename -> (rank_idx, clip_meta)
    wanted_by_split: dict[str, dict[str, tuple[int, dict[str, Any]]]] = defaultdict(dict)
    for r_idx in speaker_indices:
        if r_idx < 1 or r_idx > len(ranked):
            continue
        _, clips = ranked[r_idx - 1]
        # Берём самые длинные/богатые предложения с лучшими голосами.
        sorted_clips = sorted(clips, key=lambda c: (-c["up_votes"], -len(c["sentence"])))[:max_clips]
        for c in sorted_clips:
            fname = Path(c["path"]).name
            wanted_by_split[c["split"]][fname] = (r_idx, c)

    extracted: dict[int, list[tuple[dict[str, Any], np.ndarray, dict[str, float]]]] = defaultdict(list)

    for sp in splits:
        want_map = wanted_by_split.get(sp)
        if not want_map:
            continue
        _, tar_rel = SPLITS_INFO[sp]
        tar_path = _download_file(f"{CV_BASE_URL}/{tar_rel}", META_CACHE_DIR / Path(tar_rel).name, f"Архив аудио {sp}")
        print(f"[Распаковка] Поиск {len(want_map)} клипов в {tar_path.name} ...")
        found = 0
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                base_name = Path(member.name).name
                hit = want_map.get(base_name)
                if hit is None:
                    continue
                r_idx, meta = hit
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                mp3_bytes = fobj.read()
                wav = _decode_mp3_bytes_to_float(mp3_bytes, target_sr, ffmpeg_exe)
                if wav.size == 0:
                    continue
                q = _measure_clip_quality(wav, target_sr)
                extracted[r_idx].append((meta, wav, q))
                found += 1
                if found % 100 == 0 or found == len(want_map):
                    print(f"  Извлечено {found} / {len(want_map)} клипов...", flush=True)
                if found >= len(want_map):
                    break
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Отбор лучшего русского диктора из открытого CC0-1.0 корпуса Common Voice 22.0."
    )
    parser.add_argument("--gender", choices=["male", "female", "any"], default="male", help="Фильтр пола диктора.")
    parser.add_argument(
        "--splits",
        default="train",
        help="Сплиты Common Voice через запятую (по умолчанию train; можно train,dev,test).",
    )
    parser.add_argument("--list-only", action="store_true", help="Только показать топ-10 дикторов по TSV без скачивания аудио.")
    parser.add_argument("--audition-top", type=int, default=0, help="Оценить качество микрофона и сохранить preview WAV для топ-N дикторов.")
    parser.add_argument("--speaker-rank", type=int, default=1, help="Номер диктора из рейтинга для выгрузки (1 = лидер по объёму).")
    parser.add_argument("--voice-name", default="cc0_male_v1", help="Имя выходного датасета в training/datasets/<name>.")
    parser.add_argument("--sample-rate", type=int, default=22050, help="Целевая частота WAV (22050 для fine-tune, 48000 для обучения с нуля).")
    parser.add_argument("--max-clips", type=int, default=1500, help="Максимум клипов на диктора.")
    parser.add_argument("--min-snr-db", type=float, default=16.0, help="Минимальный SNR клипа (дБ) для попадания в чистый датасет.")
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip() in SPLITS_INFO]
    if not splits:
        splits = ["train"]

    by_speaker = _load_candidates(splits, args.gender)
    ranked = _rank_speakers(by_speaker)
    if not ranked:
        print("Не найдено ни одного подходящего диктора по заданному фильтру.")
        sys.exit(1)

    print(f"\n=== Топ-10 дикторов Common Voice 22.0 RU (CC0-1.0, пол={args.gender}, сплиты={','.join(splits)}) ===")
    for idx, (cid, clips) in enumerate(ranked[:10], start=1):
        avg_len = sum(len(c["sentence"]) for c in clips) / max(1, len(clips))
        est_min = len(clips) * 4.5 / 60.0
        print(f"  #{idx:2d} | клипов: {len(clips):4d} (~{est_min:5.1f} мин) | ср. длина: {avg_len:4.1f} симв | id={cid[:16]}...")

    if args.list_only:
        return

    ffmpeg_exe = _get_ffmpeg_exe()

    # Режим прослушивания топ-N дикторов для выбора самого чистого голоса перед выгрузкой.
    if args.audition_top > 0:
        top_n = min(args.audition_top, len(ranked))
        indices = list(range(1, top_n + 1))
        extracted = _extract_speaker_clips(ranked, indices, splits, args.sample_rate, max_clips=12, ffmpeg_exe=ffmpeg_exe)
        preview_dir = DATASETS_DIR / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Акустический рейтинг топ-{top_n} кандидатов ===")
        pause = np.zeros(int(args.sample_rate * 0.35), dtype=np.float32)
        for r_idx in indices:
            items = extracted.get(r_idx, [])
            if not items:
                continue
            avg_snr = float(np.mean([q["snr_db"] for _, _, q in items]))
            avg_clr = float(np.mean([q["clarity_db"] for _, _, q in items]))
            # Берём 5 самых чистых клипов для короткого превью.
            best5 = sorted(items, key=lambda x: -x[2]["snr_db"])[:5]
            preview_wav = np.concatenate([np.concatenate([w, pause]) for _, w, _ in best5])
            p_path = preview_dir / f"preview_speaker_{r_idx}.wav"
            _save_wav16(p_path, preview_wav, args.sample_rate)
            print(
                f"  Диктор #{r_idx}: SNR={avg_snr:5.1f} дБ | Ясность 3-8кГц={avg_clr:6.1f} дБ | превью: {p_path}"
            )
        return

    # Полная выгрузка выбранного диктора в формат LJSpeech.
    r_idx = args.speaker_rank
    if r_idx < 1 or r_idx > len(ranked):
        print(f"Некорректный --speaker-rank {r_idx} (доступно 1..{len(ranked)}).")
        sys.exit(1)

    cid, _ = ranked[r_idx - 1]
    extracted = _extract_speaker_clips(ranked, [r_idx], splits, args.sample_rate, args.max_clips, ffmpeg_exe)
    items = extracted.get(r_idx, [])
    if not items:
        print("Не удалось извлечь клипы выбранного диктора.")
        sys.exit(1)

    out_dir = DATASETS_DIR / args.voice_name
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    kept_rows: list[str] = []
    total_dur = 0.0
    rejected = 0
    best_for_preview: list[tuple[float, np.ndarray]] = []

    for i, (meta, wav, q) in enumerate(items, start=1):
        if q["dur"] < 1.3 or q["dur"] > 11.5 or q["snr_db"] < args.min_snr_db or q["clip_ratio"] > 0.015:
            rejected += 1
            continue
        clip_id = f"clip_{len(kept_rows) + 1:05d}"
        _save_wav16(wavs_dir / f"{clip_id}.wav", wav, args.sample_rate)
        kept_rows.append(f"{clip_id}|{meta['sentence']}|{meta['sentence']}")
        total_dur += q["dur"]
        best_for_preview.append((q["snr_db"], wav))

    (out_dir / "metadata.csv").write_text("\n".join(kept_rows) + "\n", encoding="utf-8")

    if best_for_preview:
        # Берём 8 равномерно разнесённых по всему датасету клипов (а не только первые/макс-SNR),
        # чтобы в preview.wav сразу слышать реальную однородность голоса по всей выборке.
        step = max(1, len(best_for_preview) // 8)
        sampled = [w for _, w in best_for_preview[::step][:8]]
        pause = np.zeros(int(args.sample_rate * 0.35), dtype=np.float32)
        prev_wav = np.concatenate([np.concatenate([w, pause]) for w in sampled])
        _save_wav16(out_dir / "preview.wav", prev_wav, args.sample_rate)

    license_info = {
        "voice_name": args.voice_name,
        "source_dataset": "fsicoli/common_voice_22_0 (Mozilla Common Voice 22.0 Russian)",
        "license": "CC0-1.0",
        "public_apk_safe": True,
        "speaker_rank": r_idx,
        "speaker_client_id": cid,
        "gender": args.gender,
        "sample_rate": args.sample_rate,
        "clips_kept": len(kept_rows),
        "clips_rejected": rejected,
        "total_duration_minutes": round(total_dur / 60.0, 2),
    }
    (out_dir / "dataset_license.json").write_text(
        json.dumps(license_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\n[Готово] Датасет '{args.voice_name}' собран: {len(kept_rows)} клипов "
        f"({total_dur / 60.0:.1f} мин, отбраковано {rejected}), лицензия CC0-1.0."
    )
    print(f"  Папка:   {out_dir}")
    print(f"  Превью:  {out_dir / 'preview.wav'}")


if __name__ == "__main__":
    main()
