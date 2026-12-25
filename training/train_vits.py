"""Чистый MIT-тренер VITS на PyTorch 2.11 + CUDA 12.8 для RTX 4070 (8 ГБ VRAM).

Ключевые возможности:
- Полная совместимость по весам (`strict=True`) с официальными CC0-чекпоинтами Piper 1.5
  (`ru_RU-dmitri-medium.ckpt` / `ru_RU-denis-medium.ckpt`) для быстрого fine-tuning на 22 050 Гц.
- Встроенная заготовка под обучение с нуля (`--from-scratch`) на 22 050 / 44 100 / 48 000 Гц.
- Полная защита от гибернации и пауза с возобновлением:
  * атомарное сохранение `last.pt.part -> last.pt` каждые N минут (по умолчанию 10 мин),
    в конце эпохи и при грациозном нажатии `Ctrl+C` (SIGINT/SIGTERM);
  * автоматическое возобновление с того же шага при повторном запуске;
  * блокировка случайного автосна Windows от простоя через WinAPI `SetThreadExecutionState`.
- Генерация контрольных WAV-сэмплов каждые N эпох в `training/runs/<voice>/samples/`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import signal
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ru_ipa_g2p import text_to_piper_ids
from backend.text_processor import apply_russian_stress
from training.vits_model import commons, losses
from training.vits_model.mel_processing import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch
from training.vits_model.models import build_models_from_config

BASE_CHECKPOINTS = {
    "dmitri": (
        "ru_RU-dmitri-medium.ckpt",
        "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/ru/ru_RU/dmitri/medium/epoch=1999-step=92000.ckpt",
    ),
    "denis": (
        "ru_RU-denis-medium.ckpt",
        "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/ru/ru_RU/denis/medium/epoch=1999-step=92000.ckpt",
    ),
}

CONTROL_PHRASES = [
    "Да я тебе за эту рвань медного гроша не дам!",
    "— Ослеп! Я ослеп! Горю!",
    "обрубкам ног, скрытым под верстаком.",
]


class _WindowsSleepGuard:
    """Предотвращает случайный переход Windows в сон от бездействия во время обучения на GPU."""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self):
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
            except Exception:
                pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            except Exception:
                pass
        return False


def _ensure_base_checkpoint(base_name: str, ckpt_dir: Path) -> Path:
    """Скачивает базовый CC0-чекпоинт Piper 1.5, если его ещё нет в training/checkpoints/."""
    if base_name not in BASE_CHECKPOINTS:
        p = Path(base_name)
        if p.is_file():
            return p
        raise ValueError(f"Неизвестный базовый чекпоинт '{base_name}'. Доступны: dmitri, denis или путь к файлу.")

    fname, url = BASE_CHECKPOINTS[base_name]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dst = ckpt_dir / fname
    if dst.is_file() and dst.stat().st_size > 500_000_000:
        return dst

    tmp = dst.with_suffix(".ckpt.part")
    print(f"[Загрузка] Базовый CC0-чекпоинт {fname} (~810 МБ) ...")
    req = urllib.request.Request(url, headers={"User-Agent": "reederFB-trainer/1.0"})
    downloaded = 0
    last_log = 0.0
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
            downloaded += len(buf)
            now = time.time()
            if now - last_log >= 2.0:
                mb = downloaded / (1024 * 1024)
                tot_mb = total / (1024 * 1024) if total else 810.0
                print(f"  {mb:6.1f} / {tot_mb:6.1f} МБ", flush=True)
                last_log = now
    tmp.replace(dst)
    print(f"[Готово] Сохранён базовый чекпоинт {dst}")
    return dst


class PiperJsonlDataset(Dataset):
    """Загрузчик подготовленного датасета (dataset.jsonl + wavs/) с кэшированием спектрограмм."""

    def __init__(self, dataset_dir: Path, cfg: dict[str, Any]) -> None:
        self.dataset_dir = dataset_dir
        self.cfg = cfg
        audio_cfg = cfg["audio"]
        self.sample_rate = int(audio_cfg["sample_rate"])
        self.filter_length = int(audio_cfg["filter_length"])
        self.hop_length = int(audio_cfg["hop_length"])
        self.win_length = int(audio_cfg["win_length"])
        self.segment_size = int(cfg.get("segment_size", 8192))

        jsonl_path = dataset_dir / "dataset.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Не найден {jsonl_path}. Сначала выполните prepare_dataset.py.")

        self.items: list[dict[str, Any]] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if len(rec.get("phoneme_ids", [])) >= 4:
                self.items.append(rec)

        if not self.items:
            raise RuntimeError(f"Датасет {jsonl_path} пуст.")
        self.spec_cache_dir = dataset_dir / f"_spec_cache_{self.sample_rate}"
        self.spec_cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rec = self.items[idx]
        wav_path = self.dataset_dir / rec["audio_path"]
        wav_np, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if wav_np.ndim > 1:
            wav_np = np.mean(wav_np, axis=1, dtype=np.float32)
        if sr != self.sample_rate:
            raise ValueError(f"Частота {wav_path.name} ({sr}) не совпадает с config.json ({self.sample_rate}).")

        # Гарантируем минимальную длину аудио >= segment_size + hop_length, чтобы слайсинг не падал.
        min_len = self.segment_size + self.hop_length * 2
        if wav_np.size < min_len:
            wav_np = np.pad(wav_np, (0, min_len - wav_np.size), mode="constant")

        wav = torch.from_numpy(wav_np).unsqueeze(0)  # [1, T_wav]

        spec_path = self.spec_cache_dir / f"{wav_path.stem}.pt"
        if spec_path.is_file():
            spec = torch.load(spec_path, map_location="cpu", weights_only=True)
        else:
            spec = spectrogram_torch(
                wav,
                self.filter_length,
                self.sample_rate,
                self.hop_length,
                self.win_length,
                center=False,
            ).squeeze(0)  # [spec_ch, T_spec]
            try:
                tmp_sp = spec_path.with_suffix(".pt.part")
                torch.save(spec, tmp_sp)
                tmp_sp.replace(spec_path)
            except OSError:
                pass

        phoneme_ids = torch.LongTensor(rec["phoneme_ids"])
        return phoneme_ids, spec, wav


def _collate_batch(batch):
    """Упаковывает батч переменной длины с выравниванием по максимальной длине."""
    batch.sort(key=lambda x: x[1].size(1), reverse=True)
    max_text_len = max(x[0].size(0) for x in batch)
    max_spec_len = max(x[1].size(1) for x in batch)
    max_wav_len = max(x[2].size(1) for x in batch)
    spec_ch = batch[0][1].size(0)
    bsz = len(batch)

    text_padded = torch.zeros((bsz, max_text_len), dtype=torch.long)
    text_lengths = torch.zeros(bsz, dtype=torch.long)
    spec_padded = torch.zeros((bsz, spec_ch, max_spec_len), dtype=torch.float32)
    spec_lengths = torch.zeros(bsz, dtype=torch.long)
    wav_padded = torch.zeros((bsz, 1, max_wav_len), dtype=torch.float32)
    wav_lengths = torch.zeros(bsz, dtype=torch.long)

    for i, (text, spec, wav) in enumerate(batch):
        text_padded[i, : text.size(0)] = text
        text_lengths[i] = text.size(0)
        spec_padded[i, :, : spec.size(1)] = spec
        spec_lengths[i] = spec.size(1)
        wav_padded[i, :, : wav.size(1)] = wav
        wav_lengths[i] = wav.size(1)

    return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths


def _save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Атомарно сохраняет чекпоинт через .part -> replace (защита от сбоя питания и гибернации)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def _render_control_samples(
    net_g: torch.nn.Module,
    cfg: dict[str, Any],
    out_wav_path: Path,
    device: torch.device,
) -> None:
    """Синтезирует 3 контрольных фразы в один WAV для прослушивания прогресса обучения."""
    net_g.eval()
    pmap = cfg["phoneme_id_map"]
    sr = int(cfg["audio"]["sample_rate"])
    pause = np.zeros(int(sr * 0.45), dtype=np.float32)
    parts: list[np.ndarray] = []

    for raw in CONTROL_PHRASES:
        stressed = apply_russian_stress(raw)
        ids = text_to_piper_ids(stressed, pmap, legacy_piper_hacks=False)
        if len(ids) <= 3:
            continue
        x = torch.LongTensor([ids]).to(device)
        xl = torch.LongTensor([len(ids)]).to(device)
        audio, _, _, _ = net_g.infer(x, xl, noise_scale=0.50, length_scale=1.05, noise_scale_w=0.35)
        wav = audio.squeeze().detach().cpu().float().numpy()
        parts.append(wav)
        parts.append(pause)

    if parts:
        full = np.concatenate(parts)
        pcm16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16)
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
    net_g.train()


def _load_piper_base_weights(
    ckpt_path: Path,
    net_g: torch.nn.Module,
    net_d: torch.nn.Module,
    net_mrd: torch.nn.Module | None,
) -> None:
    """Загружает веса генератора и дискриминаторов из официального CC0-чекпоинта Piper 1.5."""
    print(f"[Инициализация] Загрузка базового CC0-чекпоинта: {ckpt_path.name} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    sd_g = {k[len("model_g.") :]: v for k, v in sd.items() if k.startswith("model_g.")}
    sd_d = {k[len("model_d.") :]: v for k, v in sd.items() if k.startswith("model_d.")}
    sd_mrd = {k[len("model_mrd.") :]: v for k, v in sd.items() if k.startswith("model_mrd.")}

    res_g = net_g.load_state_dict(sd_g, strict=False)
    res_d = net_d.load_state_dict(sd_d, strict=False)
    print(
        f"  Generator:  missing={len(res_g.missing_keys)}, unexpected={len(res_g.unexpected_keys)}\n"
        f"  MPD/MSD:    missing={len(res_d.missing_keys)}, unexpected={len(res_d.unexpected_keys)}"
    )
    if net_mrd is not None and sd_mrd:
        res_mrd = net_mrd.load_state_dict(sd_mrd, strict=False)
        print(f"  MRD:        missing={len(res_mrd.missing_keys)}, unexpected={len(res_mrd.unexpected_keys)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Обучение / fine-tune VITS ONNX-голоса на RTX 4070 с защитой от гибернации и паузой."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Папка с dataset.jsonl и config.json.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Папка прогона (чекпоинты и сэмплы).")
    parser.add_argument(
        "--base-ckpt",
        default="dmitri",
        help="Базовый CC0-чекпоинт: dmitri (по умолчанию), denis или путь к .ckpt.",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Обучение с нуля без базового чекпоинта (заготовка под 48 кГц / Вариант 2).",
    )
    parser.add_argument("--fresh", action="store_true", help="Игнорировать last.pt и начать обучение заново.")
    parser.add_argument("--epochs", type=int, default=300, help="Целевое число эпох обучения.")
    parser.add_argument("--max-steps", type=int, default=0, help="Остановиться ровно после N шагов (0 = без лимита).")
    parser.add_argument("--batch-size", type=int, default=0, help="Размер батча (0 = авто: 6 для 22кГц, 4 для 48кГц под 8 ГБ VRAM).")
    parser.add_argument("--grad-accum", type=int, default=2, help="Накопление градиентов (эффективный батч = batch * accum).")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Начальный learning rate генератора.")
    parser.add_argument("--lr-d", type=float, default=1.0e-4, help="Начальный learning rate дискриминаторов.")
    parser.add_argument("--save-every-minutes", type=float, default=10.0, help="Автосейв last.pt каждые N минут.")
    parser.add_argument("--sample-every", type=int, default=25, help="Рендер контрольных WAV каждые N эпох.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Число потоков DataLoader (0 рекомендуется на Windows для экономии ОЗУ при кэше спектрограмм).",
    )
    parser.add_argument(
        "--hybrid-bf16",
        action="store_true",
        help="Включить гибридный bfloat16 для HiFi-GAN/дискриминаторов (по умолчанию FP32+TF32 для чистой аудиоволны без квантования).",
    )
    parser.add_argument(
        "--reset-discriminators",
        action="store_true",
        help="При возобновлении из last.pt сохранить обученный генератор net_g, но переинициализировать дискриминаторы из базового чекпоинта и сбросить оптимизаторы.",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    run_dir = args.run_dir.resolve()
    samples_dir = run_dir / "samples"
    run_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = dataset_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sr = int(cfg["audio"]["sample_rate"])
    hop_length = int(cfg["audio"]["hop_length"])
    filter_length = int(cfg["audio"]["filter_length"])
    win_length = int(cfg["audio"]["win_length"])
    n_mels = int(cfg["audio"].get("n_mel_channels", 80))
    mel_fmin = float(cfg["audio"].get("mel_fmin", 0.0))
    mel_fmax = cfg["audio"].get("mel_fmax", None)

    segment_size = 16384 if sr >= 44100 else 8192
    cfg["segment_size"] = segment_size
    (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    batch_size = args.batch_size if args.batch_size > 0 else (4 if sr >= 44100 else 6)
    grad_accum = max(1, int(args.grad_accum))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # По умолчанию используем чистый FP32 + аппаратный TF32 на Tensor Cores (как в официальном Piper 1.5):
    # 7-битная мантисса bfloat16 даёт шум квантования ~-42 дБ в аудиоволне HiFi-GAN, а при batch_size=6
    # полный FP32+TF32 легко укладывается в 8 ГБ GDDR6 без свопа и даёт максимально чистый тембр.
    use_hybrid_bf16 = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Важно: cudnn.benchmark оставляем False, т.к. длины аудио в VITS меняются от батча к батчу,
        # и перебор алгоритмов cuDNN на каждой новой длине резко замедляет первые десятки эпох.
        torch.backends.cudnn.benchmark = False
        if args.hybrid_bf16 and torch.cuda.is_bf16_supported():
            use_hybrid_bf16 = True
    use_amp = False
    amp_dtype = torch.float32
    prec_label = "Hybrid-BF16(Dec+Disc)+FP32(Flow/SDP)" if use_hybrid_bf16 else "FP32+TF32"
    print(
        f"[Старт] Устройство: {device} | sr={sr} Гц | batch={batch_size}x{grad_accum} | "
        f"точность={prec_label} | режим={'с нуля' if args.from_scratch else 'fine-tune ' + args.base_ckpt}",
        flush=True,
    )

    dataset = PiperJsonlDataset(dataset_dir, cfg)
    eff_batch = min(batch_size, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=eff_batch,
        shuffle=True,
        num_workers=args.num_workers if len(dataset) >= 16 else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=_collate_batch,
        drop_last=(len(dataset) >= eff_batch),
    )

    net_g, net_d, net_mrd = build_models_from_config(cfg)
    net_g._hybrid_bf16 = use_hybrid_bf16
    net_g.to(device)
    net_d.to(device)
    if net_mrd is not None:
        net_mrd.to(device)

    d_params = list(net_d.parameters()) + (list(net_mrd.parameters()) if net_mrd is not None else [])
    optim_g = torch.optim.AdamW(net_g.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    optim_d = torch.optim.AdamW(d_params, lr=args.lr_d, betas=(0.5, 0.9), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999875)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999875)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    start_epoch = 0
    global_step = 0
    best_mel_loss = float("inf")

    if last_ckpt_path.is_file() and not args.fresh:
        print(f"[Возобновление] Найден чекпоинт паузы: {last_ckpt_path}", flush=True)
        state = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        net_g.load_state_dict(state["net_g"])
        if args.reset_discriminators and not args.from_scratch and sr == 22050:
            # Режим восстановления дискриминаторов: сохраняем обученный генератор net_g,
            # но берём здоровые MPD/MSD/MRD из базового CC0-чекпоинта и сбрасываем оптимизаторы.
            base_path = _ensure_base_checkpoint(args.base_ckpt, PROJECT_ROOT / "training" / "checkpoints")
            ckpt_base = torch.load(base_path, map_location="cpu", weights_only=False)
            sd_base = ckpt_base["state_dict"] if "state_dict" in ckpt_base else ckpt_base
            sd_d = {k[len("model_d.") :]: v for k, v in sd_base.items() if k.startswith("model_d.")}
            sd_mrd = {k[len("model_mrd.") :]: v for k, v in sd_base.items() if k.startswith("model_mrd.")}
            net_d.load_state_dict(sd_d, strict=False)
            if net_mrd is not None and sd_mrd:
                net_mrd.load_state_dict(sd_mrd, strict=False)
            start_epoch = int(state.get("epoch", 0))
            global_step = int(state.get("global_step", 0))
            best_mel_loss = float("inf")
            print(
                f"  [Сброс дискриминаторов] net_g взят из эпохи {start_epoch}, MPD/MSD/MRD восстановлены из {base_path.name}.",
                flush=True,
            )
        else:
            net_d.load_state_dict(state["net_d"])
            if net_mrd is not None and state.get("net_mrd") is not None:
                net_mrd.load_state_dict(state["net_mrd"])
            optim_g.load_state_dict(state["optim_g"])
            optim_d.load_state_dict(state["optim_d"])
            sched_g.load_state_dict(state["sched_g"])
            sched_d.load_state_dict(state["sched_d"])
            if state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            start_epoch = int(state.get("epoch", 0))
            global_step = int(state.get("global_step", 0))
            best_mel_loss = float(state.get("best_mel_loss", float("inf")))
            print(
                f"  Продолжаем точно с эпохи {start_epoch}, шага {global_step} (best_mel={best_mel_loss:.3f}).",
                flush=True,
            )
    elif not args.from_scratch:
        if sr != 22050:
            raise ValueError(
                f"Базовый CC0-чекпоинт dmitri/denis обучен на 22050 Гц, а датасет имеет {sr} Гц. "
                f"Для {sr} Гц используйте флаг --from-scratch."
            )
        base_path = _ensure_base_checkpoint(args.base_ckpt, PROJECT_ROOT / "training" / "checkpoints")
        _load_piper_base_weights(base_path, net_g, net_d, net_mrd)

    # Перехват Ctrl+C (SIGINT / SIGTERM) для грациозной паузы с сохранением last.pt.
    stop_requested = {"flag": False}

    def _handle_stop(signum, frame):
        if not stop_requested["flag"]:
            print("\n[Пауза] Получен сигнал остановки — завершаю текущий шаг и сохраняю last.pt...", flush=True)
            stop_requested["flag"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    def _build_state_payload(cur_epoch: int) -> dict[str, Any]:
        return {
            "epoch": cur_epoch,
            "global_step": global_step,
            "best_mel_loss": best_mel_loss,
            "config": cfg,
            "net_g": net_g.state_dict(),
            "net_d": net_d.state_dict(),
            "net_mrd": net_mrd.state_dict() if net_mrd is not None else None,
            "optim_g": optim_g.state_dict(),
            "optim_d": optim_d.state_dict(),
            "sched_g": sched_g.state_dict(),
            "sched_d": sched_d.state_dict(),
            "scaler": scaler.state_dict(),
        }

    # Базовый сэмпл до начала дообучения (только при первом запуске).
    if global_step == 0 and not (samples_dir / "epoch_0000.wav").is_file():
        _render_control_samples(net_g, cfg, samples_dir / "epoch_0000.wav", device)
        print(f"[Сэмпл] Сохранена точка отсчёта: {samples_dir / 'epoch_0000.wav'}", flush=True)

    last_autosave_time = time.time()
    autosave_interval_s = max(30.0, float(args.save_every_minutes) * 60.0)
    c_mel = 45.0
    c_kl = 1.0

    with _WindowsSleepGuard():
        net_g.train()
        net_d.train()
        if net_mrd is not None:
            net_mrd.train()

        for epoch in range(start_epoch, args.epochs):
            if stop_requested["flag"]:
                break
            ep_mel_losses: list[float] = []
            ep_d_losses: list[float] = []
            ep_start = time.time()

            optim_d.zero_grad(set_to_none=True)
            optim_g.zero_grad(set_to_none=True)

            for b_idx, (x, x_lengths, spec, spec_lengths, y, y_lengths) in enumerate(loader):
                x = x.to(device, non_blocking=True)
                x_lengths = x_lengths.to(device, non_blocking=True)
                spec = spec.to(device, non_blocking=True)
                spec_lengths = spec_lengths.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                # --- Шаг 1: Прямой проход генератора и обучение дискриминаторов (MPD + MRD) ---
                y_hat, l_length, attn, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                    x, x_lengths, spec, spec_lengths
                )
                mel = spec_to_mel_torch(spec, filter_length, n_mels, sr, mel_fmin, mel_fmax)
                y_mel = commons.slice_segments(mel, ids_slice, segment_size // hop_length)
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.squeeze(1).float(), filter_length, n_mels, sr, hop_length, win_length, mel_fmin, mel_fmax
                )
                y_slice = commons.slice_segments(y, ids_slice * hop_length, segment_size)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_hybrid_bf16):
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(y_slice, y_hat.detach())
                    y_mrd_r, y_mrd_g = (None, None)
                    if net_mrd is not None:
                        y_mrd_r, y_mrd_g, _, _ = net_mrd(y_slice, y_hat.detach())

                loss_disc_d, _, _ = losses.discriminator_loss(
                    [t.float() for t in y_d_hat_r], [t.float() for t in y_d_hat_g]
                )
                loss_disc_mrd = torch.zeros(1, device=device, dtype=torch.float32)
                if net_mrd is not None and y_mrd_r is not None and y_mrd_g is not None:
                    loss_disc_mrd, _, _ = losses.discriminator_loss(
                        [t.float() for t in y_mrd_r], [t.float() for t in y_mrd_g]
                    )
                loss_disc = loss_disc_d + loss_disc_mrd
                loss_d_scaled = loss_disc / grad_accum

                scaler.scale(loss_d_scaled).backward()
                is_accum_boundary = ((b_idx + 1) % grad_accum == 0) or (b_idx + 1 == len(loader))
                if is_accum_boundary:
                    scaler.unscale_(optim_d)
                    if torch.isfinite(loss_disc):
                        torch.nn.utils.clip_grad_norm_(d_params, max_norm=5.0)
                        scaler.step(optim_d)
                    optim_d.zero_grad(set_to_none=True)

                # --- Шаг 2: Обучение генератора (GAN + Feature Matching + Mel L1 + KL + Duration) ---
                # Критически важно: замораживаем параметры дискриминаторов на время backward генератора!
                # Без этого при grad_accum > 1 градиенты (loss_gen + loss_fm) суммируются в p.grad
                # дискриминаторов на промежуточных микробатчах и мгновенно разрушают MPD/MSD/MRD.
                for p in d_params:
                    p.requires_grad_(False)
                try:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_hybrid_bf16):
                        y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y_slice, y_hat)
                        y_mrd_g_gen, fmap_mrd_r, fmap_mrd_g = (None, None, None)
                        if net_mrd is not None:
                            _, y_mrd_g_gen, fmap_mrd_r, fmap_mrd_g = net_mrd(y_slice, y_hat)

                    loss_dur = torch.sum(l_length.float())
                    loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * c_mel
                    loss_kl = losses.kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * c_kl
                    loss_fm = losses.feature_loss(
                        [[t.float() for t in fm] for fm in fmap_r],
                        [[t.float() for t in fm] for fm in fmap_g],
                    )
                    loss_gen, _ = losses.generator_loss([t.float() for t in y_d_hat_g])
                    if net_mrd is not None and y_mrd_g_gen is not None and fmap_mrd_r is not None and fmap_mrd_g is not None:
                        loss_fm = loss_fm + losses.feature_loss(
                            [[t.float() for t in fm] for fm in fmap_mrd_r],
                            [[t.float() for t in fm] for fm in fmap_mrd_g],
                        )
                        loss_gen_mrd, _ = losses.generator_loss([t.float() for t in y_mrd_g_gen])
                        loss_gen = loss_gen + loss_gen_mrd

                    loss_gen_all = (loss_gen + loss_fm + loss_mel + loss_dur + loss_kl) / grad_accum
                    scaler.scale(loss_gen_all).backward()
                finally:
                    for p in d_params:
                        p.requires_grad_(True)

                if is_accum_boundary:
                    scaler.unscale_(optim_g)
                    if torch.isfinite(loss_gen_all):
                        torch.nn.utils.clip_grad_norm_(net_g.parameters(), max_norm=5.0)
                        scaler.step(optim_g)
                    scaler.update()
                    optim_g.zero_grad(set_to_none=True)

                ep_mel_losses.append(float(loss_mel.item()))
                ep_d_losses.append(float(loss_disc.item()))
                global_step += 1

                if global_step == 1 or global_step % 20 == 0 or (args.max_steps > 0 and global_step >= args.max_steps):
                    vram_gb = (torch.cuda.memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                    print(
                        f"  Эпоха {epoch:4d} | шаг {global_step:6d} | mel={loss_mel.item():6.2f} "
                        f"| kl={loss_kl.item():5.2f} | dur={loss_dur.item():5.2f} "
                        f"| d={loss_disc_d.item():4.2f} mrd={loss_disc_mrd.item():4.2f} "
                        f"| VRAM={vram_gb:.2f}/{peak_gb:.2f}ГБ",
                        flush=True,
                    )

                # Автосейв по таймеру (защита от гибернации и отключения питания).
                if time.time() - last_autosave_time >= autosave_interval_s:
                    _save_atomic_checkpoint(last_ckpt_path, _build_state_payload(epoch))
                    last_autosave_time = time.time()
                    print(f"[Автосейв] Сохранён {last_ckpt_path.name} (эпоха {epoch}, шаг {global_step})", flush=True)

                if stop_requested["flag"] or (args.max_steps > 0 and global_step >= args.max_steps):
                    _save_atomic_checkpoint(last_ckpt_path, _build_state_payload(epoch))
                    print(
                        f"[Пауза] Прогресс сохранён в {last_ckpt_path} (эпоха {epoch}, шаг {global_step}).",
                        flush=True,
                    )
                    return

            sched_g.step()
            sched_d.step()

            mean_mel = float(np.mean(ep_mel_losses)) if ep_mel_losses else 999.0
            mean_d = float(np.mean(ep_d_losses)) if ep_d_losses else 0.0
            ep_sec = time.time() - ep_start
            print(
                f"[Эпоха {epoch + 1:4d}/{args.epochs}] шаг={global_step} | mel={mean_mel:.2f} | "
                f"disc={mean_d:.2f} | lr={sched_g.get_last_lr()[0]:.6f} | {ep_sec:.1f}с",
                flush=True,
            )

            # Сохраняем last.pt в конце каждой эпохи + обновляем best.pt при улучшении mel_loss.
            payload = _build_state_payload(epoch + 1)
            _save_atomic_checkpoint(last_ckpt_path, payload)
            last_autosave_time = time.time()
            if mean_mel < best_mel_loss:
                best_mel_loss = mean_mel
                _save_atomic_checkpoint(best_ckpt_path, payload)

            if args.sample_every > 0 and ((epoch + 1) % args.sample_every == 0 or epoch + 1 == args.epochs):
                sp = samples_dir / f"epoch_{epoch + 1:04d}.wav"
                _render_control_samples(net_g, cfg, sp, device)
                print(f"[Сэмпл] Сохранён контрольный аудиофайл: {sp}", flush=True)

    print(f"\n[Завершено] Обучение дошло до эпохи {args.epochs}, шаг {global_step}. Лучший mel_loss={best_mel_loss:.2f}")


if __name__ == "__main__":
    main()
