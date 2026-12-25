"""Экспорт обученного PyTorch-чекпоинта VITS (best.pt / last.pt) в формат ONNX для reederFB.

Создаёт готовую пару файлов `model.onnx` + `model.onnx.json` + `meta.json`, полностью
совместимую с `backend/onnx_tts_engine.py` (Windows) и `OnnxVitsEngine.java` (Android).
Выполняет автоматическую проверку через `onnx.checker` и тестовый синтез в `onnxruntime`
с измерением RTF и сохранением проверочного WAV.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ru_ipa_g2p import text_to_piper_ids
from backend.text_processor import apply_russian_stress
from training.vits_model.models import SynthesizerTrn, build_models_from_config


class _OnnxInferWrapper(torch.nn.Module):
    """Тонкая обёртка вокруг SynthesizerTrn.infer с точным контрактом Piper ONNX."""

    def __init__(self, net_g: SynthesizerTrn) -> None:
        super().__init__()
        self.net_g = net_g

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        noise_scale = scales[0]
        length_scale = scales[1]
        noise_scale_w = scales[2]
        audio = self.net_g.infer(
            text,
            text_lengths,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
        )[0]
        # Контракт Piper ONNX: [batch, 1, 1, samples]
        return audio.unsqueeze(1)


def _remove_all_weight_norms(net_g: SynthesizerTrn) -> None:
    """Сливает weight_norm в обычные веса для ускорения инференса в ONNX Runtime."""
    try:
        net_g.dec.remove_weight_norm()
    except Exception:
        pass
    try:
        net_g.enc_q.enc.remove_weight_norm()
    except Exception:
        pass
    for flow in net_g.flow.flows:
        if hasattr(flow, "enc"):
            try:
                flow.enc.remove_weight_norm()
            except Exception:
                pass


def export_checkpoint_to_onnx(
    *,
    ckpt_path: Path,
    out_dir: Path,
    voice_id: str,
    display_name: str,
    gender: str = "male",
    license_name: str = "CC0-1.0",
    install_to_reeder: bool = False,
) -> Path:
    """Выполняет полный цикл экспорта и валидации ONNX-модели."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg: dict[str, Any] = state["config"]
    ckpt_epoch = state.get("epoch", "?")
    ckpt_step = state.get("global_step", "?")
    print(f"[Чекпоинт] {ckpt_path.name}: эпоха={ckpt_epoch}, шаг={ckpt_step}")

    net_g, _, _ = build_models_from_config(cfg)
    net_g.load_state_dict(state["net_g"], strict=True)
    net_g.eval()
    _remove_all_weight_norms(net_g)

    wrapper = _OnnxInferWrapper(net_g).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    cfg_out_path = out_dir / "model.onnx.json"
    meta_out_path = out_dir / "meta.json"

    dummy_ids = torch.LongTensor([[1, 0, 3, 0, 14, 0, 28, 0, 120, 0, 27, 0, 30, 0, 2]])
    dummy_lengths = torch.LongTensor([dummy_ids.shape[1]])
    dummy_scales = torch.FloatTensor([0.45, 1.0, 0.30])

    print(f"[Экспорт] Конвертация {ckpt_path.name} -> {onnx_path} ...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_lengths, dummy_scales),
            str(onnx_path),
            opset_version=15,
            do_constant_folding=True,
            input_names=["input", "input_lengths", "scales"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size", 1: "phonemes"},
                "input_lengths": {0: "batch_size"},
                "output": {0: "batch_size", 3: "time"},
            },
            dynamo=False,
        )

    # Проверяем граф ONNX на корректность.
    import onnx

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[Валидация] onnx.checker пройден успешно ({size_mb:.1f} МБ).")

    # Сохраняем model.onnx.json и meta.json в точном формате reederFB.
    # Для собственных голосов оптимальный баланс живости и ровного ритма: noise_scale=0.50, noise_w=0.35.
    sr = int(cfg["audio"]["sample_rate"])
    export_cfg = {
        "audio": {"sample_rate": sr, "quality": cfg["audio"].get("quality", "medium")},
        "espeak": {"voice": "ru"},
        "phoneme_type": "reederfb_ru_ipa",
        "g2p_version": 2,
        "num_symbols": int(cfg.get("num_symbols", 256)),
        "num_speakers": 1,
        "inference": {"noise_scale": 0.50, "length_scale": 1.05, "noise_w": 0.35},
        "speaker_id_map": {},
        "language": cfg.get("language", {"code": "ru_RU", "family": "ru", "name_native": "Русский"}),
        "dataset": voice_id,
        "phoneme_id_map": cfg["phoneme_id_map"],
    }
    cfg_out_path.write_text(json.dumps(export_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "id": voice_id,
        "name": display_name,
        "gender": "female" if gender == "female" else "male",
        "hint": f"Собственный обученный ONNX VITS голос ({sr} Гц, {license_name}).",
        "license": license_name,
    }
    meta_out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Автотест в ONNX Runtime: проверяем RTF, отсутствие NaN и сохраняем контрольный WAV.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_text = apply_russian_stress("Съешь же ещё этих мягких французских булок, да выпей чаю!")
    ids = text_to_piper_ids(test_text, export_cfg["phoneme_id_map"], legacy_piper_hacks=False)
    t0 = time.perf_counter()
    out = sess.run(
        None,
        {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": np.array([0.50, 1.05, 0.35], dtype=np.float32),
        },
    )[0]
    elapsed = time.perf_counter() - t0
    wav = np.asarray(out, dtype=np.float32).reshape(-1)
    if wav.size == 0 or not np.all(np.isfinite(wav)):
        raise RuntimeError("Экспортированная модель ONNX вернула пустой сигнал или NaN.")
    dur = float(wav.size) / float(sr)
    rtf = elapsed / max(0.01, dur)
    test_wav_path = out_dir / "verify_pangram.wav"
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(test_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    print(f"[ONNX Runtime] Тест панграммы: {dur:.2f} с аудио за {elapsed:.3f} с (RTF={rtf:.3f}) -> {test_wav_path}")

    if install_to_reeder:
        dst_dir = PROJECT_ROOT / "models" / "onnx_voices" / voice_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_path, dst_dir / "model.onnx")
        shutil.copy2(cfg_out_path, dst_dir / "model.onnx.json")
        shutil.copy2(meta_out_path, dst_dir / "meta.json")
        print(f"[Установлено] Голос подключён в reederFB (Windows): {dst_dir}")
        print(f"  Для Android скопируйте на телефон файлы model.onnx и model.onnx.json и нажмите «Импорт ONNX».")

    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт обученного VITS-чекпоинта в ONNX для reederFB.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Путь к best.pt или last.pt.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Папка вывода model.onnx + model.onnx.json.")
    parser.add_argument("--voice-id", default="ru_RU-custom-cc0", help="Технический ID голоса.")
    parser.add_argument("--name", default="Мой диктор (ONNX · CC0)", help="Отображаемое имя в списке дикторов.")
    parser.add_argument("--gender", choices=["male", "female"], default="male", help="Пол диктора.")
    parser.add_argument("--license", default="CC0-1.0", help="Лицензия датасета (CC0-1.0 для публичного APK).")
    parser.add_argument("--install", action="store_true", help="Сразу установить голос в models/onnx_voices/<voice_id>/.")
    args = parser.parse_args()

    export_checkpoint_to_onnx(
        ckpt_path=args.ckpt.resolve(),
        out_dir=args.out_dir.resolve(),
        voice_id=args.voice_id,
        display_name=args.name,
        gender=args.gender,
        license_name=args.license,
        install_to_reeder=args.install,
    )


if __name__ == "__main__":
    main()
