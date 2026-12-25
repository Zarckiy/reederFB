"""Экспорт аудиокниг в формат M4B (AAC + оглавление глав + встроенная обложка FB2) для Windows.

Использует локальный бинарник ffmpeg (приоритет поиска: tools/ffmpeg/ffmpeg.exe -> PATH ->
imageio_ffmpeg внутри .venv), не требуя ручной установки в систему.
Позволяет собирать единый компактный файл .m4b (в 15-20 раз меньше WAV),
который открывается с главами и обложкой в любых плеерах аудиокниг (Windows, Android, iOS).
"""

from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .config import BASE_DIR

logger = logging.getLogger("reederfb.m4b")


@dataclass(frozen=True)
class M4bChapterSpec:
    """Описание одной главы для встраивания в таблицу глав FFMETADATA и склейки в M4B."""

    title: str
    wav_path: Path
    duration_sec: float


def find_ffmpeg_executable() -> str | None:
    """Ищет исполняемый файл ffmpeg: локально в tools/, в системном PATH или в imageio_ffmpeg."""
    local_candidates = [
        BASE_DIR / "tools" / "ffmpeg" / "ffmpeg.exe",
        BASE_DIR / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
    ]
    for cand in local_candidates:
        if cand.is_file():
            return str(cand)

    in_path = shutil.which("ffmpeg")
    if in_path:
        return in_path

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    return None


def _escape_ffmeta(value: str) -> str:
    """Экранирует спецсимволы в значениях формата FFMETADATA1 (= ; # \\ и переносы строк)."""
    cleaned = re.sub(r"[\r\n]+", " ", (value or "").strip())
    return (
        cleaned.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
    )


def _write_ffmetadata(
    meta_path: Path,
    *,
    title: str,
    author: str,
    chapters: Sequence[M4bChapterSpec],
) -> float:
    """Записывает файл метаданных FFMETADATA1 с точными границами глав в миллисекундах."""
    lines = [
        ";FFMETADATA1",
        f"title={_escape_ffmeta(title)}",
        f"album={_escape_ffmeta(title)}",
        f"artist={_escape_ffmeta(author)}",
        f"album_artist={_escape_ffmeta(author)}",
        "genre=Audiobook",
        "comment=Generated offline by reederFB",
    ]
    cursor_ms = 0
    for ch in chapters:
        dur_ms = max(100, int(round(max(0.0, ch.duration_sec) * 1000.0)))
        start_ms = cursor_ms
        end_ms = cursor_ms + dur_ms
        lines.extend(
            [
                "",
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
                f"title={_escape_ffmeta(ch.title)}",
            ]
        )
        cursor_ms = end_ms

    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return round(cursor_ms / 1000.0, 2)


def _decode_cover_data_url(cover_data_url: str | None, temp_dir: Path) -> Path | None:
    """Извлекает бинарную обложку книги из data URL (data:image/...;base64,...) во временный файл."""
    if not cover_data_url or not cover_data_url.startswith("data:image/"):
        return None
    m = re.match(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", cover_data_url, re.DOTALL)
    if not m:
        return None
    fmt = m.group(1).lower()
    ext = ".png" if "png" in fmt else ".jpg"
    try:
        raw = base64.b64decode(m.group(2))
        if len(raw) < 64:
            return None
        out = temp_dir / f"cover{ext}"
        out.write_bytes(raw)
        return out
    except Exception:
        return None


def build_m4b_from_chapter_wavs(
    *,
    output_path: Path,
    chapters: Sequence[M4bChapterSpec],
    book_title: str,
    author: str,
    cover_data_url: str | None = None,
    bitrate_kbps: int = 96,
    cancel_check: Callable[[], bool] | None = None,
    on_proc_started: Callable[[subprocess.Popen[str] | None], None] | None = None,
) -> float:
    """Собирает единый файл аудиокниги .m4b из списка временных WAV-файлов глав.

    Кодирует аудио в AAC-LC моно (по умолчанию 96 кбит/с), встраивает оглавление глав
    (QuickTime + Nero chpl через FFMETADATA), метаданные книги и обложку (если есть).
    Возвращает общую длительность собранной аудиокниги в секундах.
    """
    if not chapters:
        raise ValueError("Нет озвученных глав для сборки M4B.")

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError(
            "Не найден ffmpeg для сборки M4B. Установите imageio-ffmpeg в .venv или положите ffmpeg.exe в tools/ffmpeg/."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bitrate = max(48, min(192, int(bitrate_kbps)))
    logger.info(
        "Старт сборки M4B '%s': глав=%d, битрейт=%d кбит/с, ffmpeg=%s",
        output_path.name,
        len(chapters),
        bitrate,
        ffmpeg_exe,
    )

    with tempfile.TemporaryDirectory(prefix="reederfb_m4b_") as tmp_str:
        tmp_dir = Path(tmp_str)
        concat_path = tmp_dir / "chapters.txt"
        meta_path = tmp_dir / "ffmetadata.txt"

        # Формируем безопасный список concat-демуксера ffmpeg с экранированием одинарных кавычек.
        concat_lines: list[str] = []
        for ch in chapters:
            abs_posix = str(ch.wav_path.resolve()).replace("'", "'\\''")
            concat_lines.append(f"file '{abs_posix}'")
        concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        total_duration = _write_ffmetadata(
            meta_path,
            title=book_title,
            author=author or "Неизвестный автор",
            chapters=chapters,
        )
        cover_path = _decode_cover_data_url(cover_data_url, tmp_dir)

        cmd: list[str] = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-i",
            str(meta_path),
        ]

        if cover_path is not None:
            cmd.extend(["-i", str(cover_path)])
            cmd.extend(
                [
                    "-map",
                    "0:a:0",
                    "-map",
                    "2:v:0",
                    "-map_metadata",
                    "1",
                    "-map_chapters",
                    "1",
                    "-c:a",
                    "aac",
                    "-b:a",
                    f"{bitrate}k",
                    "-ac",
                    "1",
                    "-c:v",
                    "copy",
                    "-disposition:v:0",
                    "attached_pic",
                ]
            )
        else:
            cmd.extend(
                [
                    "-map",
                    "0:a:0",
                    "-map_metadata",
                    "1",
                    "-map_chapters",
                    "1",
                    "-c:a",
                    "aac",
                    "-b:a",
                    f"{bitrate}k",
                    "-ac",
                    "1",
                ]
            )

        cmd.extend(
            [
                "-brand",
                "M4B ",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(output_path),
            ]
        )

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        if on_proc_started is not None:
            on_proc_started(proc)
        try:
            while proc.poll() is None:
                if cancel_check is not None and cancel_check():
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    try:
                        output_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise InterruptedError("Сборка M4B отменена пользователем.")
                time.sleep(0.2)
            stdout_txt, stderr_txt = proc.communicate()
        finally:
            if on_proc_started is not None:
                on_proc_started(None)

        if proc.returncode != 0 or not output_path.is_file():
            err_tail = (stderr_txt or stdout_txt or "неизвестная ошибка ffmpeg").strip()
            logger.error("Сбой сборки M4B '%s' (rc=%s): %s", output_path.name, proc.returncode, err_tail[-400:])
            raise RuntimeError(f"Ошибка кодирования M4B (ffmpeg): {err_tail}")

    size_mb = output_path.stat().st_size / (1024.0 * 1024.0) if output_path.is_file() else 0.0
    logger.info("M4B собран: '%s' (%.1f МБ, длительность=%.1f с)", output_path.name, size_mb, total_duration)
    return total_duration
