"""Студийный движок TTS на базе Fun-CosyVoice3-0.5B (Apache-2.0, Windows CUDA) для reederFB.

Реализует Этап 3.2 + интеграцию с 2-ступенчатой ASR-верификацией (Этап 3.3):
- zero-shot клонирование голоса по 5–15 сек эталону (пользовательские эталоны в data/studio_voices/
  или автоматический синтез эталона для любого встроенного голоса Silero / ONNX VITS);
- нативное управление эмоциями (whisper, angry, sad, excited, thought) через inference_instruct2;
- кэширование speaker-эмбеддингов (add_zero_shot_spk) для быстрого и стабильного рендера глав;
- авто-выгрузка из VRAM (unload -> gc.collect -> torch.cuda.empty_cache) для RTX 4070 8 ГБ;
- 2-ступенчатая проверка качества (сек/слог + GigaAM-v3-CTC ONNX CPU) с автоматическим
  пересинтезом (другой seed) и безопасным фолбэком на Silero/ONNX при сбое LLM-TTS.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import math
import random
import re
import sys
import threading
import time
import types
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from .asr_verifier import AsrVerificationResult, shared_asr_verifier
from .audio_utils import resample_audio, save_wav_file, to_mono_float32, trim_silence
from .config import (
    COSYVOICE_MODEL_DIR,
    COSYVOICE_TOOLS_DIR,
    CUDA_LOCK,
    STUDIO_VOICES_DIR,
    ensure_directories,
)

# Опорная русская фраза для автоматического создания эталонного 6-сек сэмпла из голосов Silero/ONNX.
_AUTO_REF_TEXT = (
    "Вечерний ветер тихо шелестел листвой, когда они остановились у старых каменных ворот и прислушались."
)

# Инструкции стиля для Fun-CosyVoice3-0.5B (официальный формат с <|endofprompt|>).
_COSYVOICE3_EMOTION_INSTRUCT: dict[str, str] = {
    "whisper": "You are a helpful assistant. Please say a sentence in a very soft whispering voice.<|endofprompt|>",
    "angry": "You are a helpful assistant. Please speak in an angry, sharp, forceful voice.<|endofprompt|>",
    "sad": "You are a helpful assistant. Please speak in a sad, tired, slow voice.<|endofprompt|>",
    "excited": "You are a helpful assistant. Please speak in a very happy, energetic, excited voice.<|endofprompt|>",
    "thought": "You are a helpful assistant. Please speak softly and thoughtfully, like an inner monologue.<|endofprompt|>",
}

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…;])\s+")
# Потоковое состояние для прерывания длинного декодирования LLM и периодической очистки кэша CUDA.
_STUDIO_TLS = threading.local()
_CUDA_CLEAR_INTERVAL = 25
_STATIC_CACHE_MAX_LEN = 1280
logger = logging.getLogger("reederfb.tts.studio")


class _QwenCudaGraphDecoder:
    """Ускоритель авторегрессии Qwen2 в CosyVoice 3.0 на базе StaticCache + torch.cuda.CUDAGraph.

    Убирает накладные расходы Python/transformers (~29.9 мс/токен -> ~5.6 мс/токен) при побитовом
    совпадении с обычным проходом (max_abs_diff = 0.000000).
    """

    def __init__(self, qwen_lm: Any, max_cache_len: int = _STATIC_CACHE_MAX_LEN) -> None:
        import torch
        from transformers import StaticCache

        self._lm = qwen_lm
        self._qwen_backbone = qwen_lm.llm.model.model
        self._cfg = qwen_lm.llm.model.config
        self._device = next(self._qwen_backbone.parameters()).device
        self._dtype = next(self._qwen_backbone.parameters()).dtype
        self._max_cache_len = int(max_cache_len)
        self._min_mask_val = float(torch.finfo(self._dtype).min)

        self._cache = StaticCache(
            config=self._cfg,
            max_batch_size=1,
            max_cache_len=self._max_cache_len,
            device=self._device,
            dtype=self._dtype,
        )
        hidden_dim = int(qwen_lm.llm_input_size)
        self._static_x = torch.zeros((1, 1, hidden_dim), device=self._device, dtype=self._dtype)
        self._static_pos = torch.tensor([0], device=self._device, dtype=torch.long)
        self._static_pos_ids = torch.tensor([[0]], device=self._device, dtype=torch.long)
        self._static_mask = torch.full(
            (1, 1, 1, self._max_cache_len),
            self._min_mask_val,
            device=self._device,
            dtype=self._dtype,
        )
        self._static_logits: Any = None
        self._graph: Any = None
        self._disabled = False
        self._capture_graph()

    def _capture_graph(self) -> None:
        import torch

        with torch.inference_mode():
            # Завершаем все предыдущие операции на GPU перед прогревом и захватом графа.
            torch.cuda.synchronize(self._device)
            self._cache.reset()
            pre_len = 16
            x_pre = torch.zeros((1, pre_len, self._lm.llm_input_size), device=self._device, dtype=self._dtype)
            pos_pre = torch.arange(pre_len, device=self._device, dtype=torch.long)
            self._qwen_backbone(
                inputs_embeds=x_pre,
                past_key_values=self._cache,
                cache_position=pos_pre,
                use_cache=True,
                return_dict=True,
            )
            self._static_mask.fill_(self._min_mask_val)
            self._static_mask[:, :, :, :pre_len] = 0.0

            side_stream = torch.cuda.Stream(device=self._device)
            side_stream.wait_stream(torch.cuda.current_stream(self._device))
            with torch.cuda.stream(side_stream):
                for w in range(3):
                    cur_p = pre_len + w
                    self._static_pos.fill_(cur_p)
                    self._static_pos_ids.fill_(cur_p)
                    self._static_mask[:, :, :, cur_p] = 0.0
                    h = self._qwen_backbone(
                        inputs_embeds=self._static_x,
                        attention_mask=self._static_mask,
                        past_key_values=self._cache,
                        cache_position=self._static_pos,
                        position_ids=self._static_pos_ids,
                        use_cache=True,
                        return_dict=True,
                    ).last_hidden_state
                    self._static_logits = self._lm.llm_decoder(h[:, -1])
            torch.cuda.current_stream(self._device).wait_stream(side_stream)

            graph = torch.cuda.CUDAGraph()
            cur_p = pre_len + 3
            self._static_pos.fill_(cur_p)
            self._static_pos_ids.fill_(cur_p)
            self._static_mask[:, :, :, cur_p] = 0.0
            # Захватываем граф строго на выделенном side_stream с режимом capture_error_mode="thread_local":
            # в сочетании с междвижковым CUDA_LOCK это исключает cudaErrorStreamCaptureUnsupported /
            # cudaErrorStreamCaptureInvalidated и не повреждает глобальное состояние CUDA RNG при сбое.
            with torch.cuda.graph(graph, stream=side_stream, capture_error_mode="thread_local"):
                h_g = self._qwen_backbone(
                    inputs_embeds=self._static_x,
                    attention_mask=self._static_mask,
                    past_key_values=self._cache,
                    cache_position=self._static_pos,
                    position_ids=self._static_pos_ids,
                    use_cache=True,
                    return_dict=True,
                ).last_hidden_state
                self._static_logits = self._lm.llm_decoder(h_g[:, -1])
            torch.cuda.current_stream(self._device).wait_stream(side_stream)
            self._graph = graph

    def can_run(self, lm_input: Any, max_len: int) -> bool:
        return (
            not self._disabled
            and self._graph is not None
            and bool(lm_input.is_cuda)
            and lm_input.dtype == self._dtype
            and (int(lm_input.shape[1]) + int(max_len)) <= self._max_cache_len
        )

    def decode_steps(
        self,
        lm_input: Any,
        sampling: int,
        min_len: int,
        max_len: int,
        cancel_cb: Callable[[], bool] | None,
    ):
        import torch

        if max_len <= 0:
            return
        prefill_len = int(lm_input.shape[1])
        self._cache.reset()
        pos_pre = torch.arange(prefill_len, device=self._device, dtype=torch.long)
        pre_h = self._qwen_backbone(
            inputs_embeds=lm_input,
            past_key_values=self._cache,
            cache_position=pos_pre,
            use_cache=True,
            return_dict=True,
        ).last_hidden_state
        self._static_mask.fill_(self._min_mask_val)
        self._static_mask[:, :, :, :prefill_len] = 0.0

        out_tokens: list[int] = []
        first_logp = self._lm.llm_decoder(pre_h[:, -1]).float().log_softmax(dim=-1)
        top_ids = self._lm.sampling_ids(
            first_logp.squeeze(dim=0),
            out_tokens,
            sampling,
            ignore_eos=(0 < min_len),
        )
        if top_ids in self._lm.stop_token_ids:
            return
        yield top_ids
        out_tokens.append(top_ids)

        cur_pos = prefill_len
        for i in range(1, max_len):
            if (i & 7) == 0 and cancel_cb is not None and cancel_cb():
                break
            self._static_x.copy_(self._lm.speech_embedding.weight[top_ids].reshape(1, 1, -1))
            self._static_pos.fill_(cur_pos)
            self._static_pos_ids.fill_(cur_pos)
            self._static_mask[:, :, :, cur_pos] = 0.0
            self._graph.replay()
            logp = self._static_logits.float().log_softmax(dim=-1)
            top_ids = self._lm.sampling_ids(
                logp.squeeze(dim=0),
                out_tokens,
                sampling,
                ignore_eos=(i < min_len),
            )
            if top_ids in self._lm.stop_token_ids:
                break
            yield top_ids
            out_tokens.append(top_ids)
            cur_pos += 1


def _split_studio_sentences(text: str, max_chars: int = 220) -> list[str]:
    """Разбивает длинный абзац книги на естественные предложения (<= 220 симв.) для стабильного LLM-TTS.

    Короткие фразы исключают дрейф внимания в CosyVoice3 и позволяют ASR-верификатору
    пересинтезировать только одну проблемную фразу, а не весь абзац целиком.
    """
    clean = re.sub(r"\s+", " ", (text or "").replace("+", "")).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for part in raw_parts:
        if len(part) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            # Если отдельное предложение слишком длинное, аккуратно режем по запятым/тире/пробелам.
            sub_words = part.split(" ")
            sub_buf = ""
            for w in sub_words:
                cand = f"{sub_buf} {w}".strip()
                if len(cand) <= max_chars:
                    sub_buf = cand
                else:
                    if sub_buf:
                        chunks.append(sub_buf)
                    sub_buf = w
            if sub_buf:
                chunks.append(sub_buf)
            continue

        cand = f"{buf} {part}".strip() if buf else part
        if len(cand) <= max_chars:
            buf = cand
        else:
            if buf:
                chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)
    return chunks


def _rate_to_speed_float(silero_rate: str) -> float:
    """Переводит настройку темпа читалки в множитель speed для CosyVoice3."""
    mapping = {
        "x-slow": 0.80,
        "slow": 0.86,
        "90%": 0.92,
        "medium": 1.00,
        "110%": 1.08,
        "fast": 1.16,
    }
    return float(mapping.get(silero_rate or "medium", 1.0))


def _install_cosyvoice_shims() -> None:
    """Подключает tools/cosyvoice в sys.path и ставит безопасные шимы совместимости под PyTorch 2.11."""
    tools_str = str(COSYVOICE_TOOLS_DIR)
    matcha_str = str(COSYVOICE_TOOLS_DIR / "third_party" / "Matcha-TTS")
    for p in (matcha_str, tools_str):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)

    # 1. Лёгкий шим modelscope, если пакет не установлен (мы всегда грузим локальную папку models/cosyvoice3).
    if "modelscope" not in sys.modules:
        try:
            import modelscope  # noqa: F401
        except ImportError:
            ms_mod = types.ModuleType("modelscope")

            def _hf_fallback_download(repo_id: str, local_dir: str | None = None, **kwargs: Any) -> str:
                from huggingface_hub import snapshot_download

                return snapshot_download(repo_id=repo_id, local_dir=local_dir)

            ms_mod.snapshot_download = _hf_fallback_download  # type: ignore[attr-defined]
            sys.modules["modelscope"] = ms_mod

    # 2. Лёгкий шим whisper.log_mel_spectrogram (MIT, чистый PyTorch + librosa mel-банк),
    # чтобы не ставить тяжёлый openai-whisper с несовместимыми пинами.
    if "whisper" not in sys.modules:
        try:
            import whisper  # noqa: F401
        except ImportError:
            import librosa
            import torch

            w_mod = types.ModuleType("whisper")
            _mel_cache: dict[int, Any] = {}

            def _log_mel_spectrogram(audio: Any, n_mels: int = 80, padding: int = 0, device: Any = None) -> Any:
                if not torch.is_tensor(audio):
                    audio = torch.from_numpy(np.asarray(audio, dtype=np.float32))
                audio = audio.to(dtype=torch.float32)
                if device is not None:
                    audio = audio.to(device)
                if padding > 0:
                    audio = torch.nn.functional.pad(audio, (0, padding))
                window = torch.hann_window(400, device=audio.device)
                stft = torch.stft(audio, 400, 160, window=window, return_complex=True)
                magnitudes = stft[..., :-1].abs() ** 2

                fb = _mel_cache.get(n_mels)
                if fb is None:
                    mel_np = librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels).astype(np.float32)
                    fb = torch.from_numpy(mel_np)
                    _mel_cache[n_mels] = fb
                mel_spec = fb.to(audio.device) @ magnitudes
                log_spec = torch.clamp(mel_spec, min=1e-10).log10()
                log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
                return (log_spec + 4.0) / 4.0

            w_mod.log_mel_spectrogram = _log_mel_spectrogram  # type: ignore[attr-defined]
            sys.modules["whisper"] = w_mod

    # 3. Лёгкий шим matcha.utils / matcha.utils.pylogger (CosyVoice использует из Matcha-TTS только BASECFM,
    # а matcha.utils тянет тренировочные пакеты lightning/matplotlib/wget; глобальный sys.modules не засоряем).
    if "matcha.utils" not in sys.modules:
        import importlib.machinery

        mu = types.ModuleType("matcha.utils")
        mu.__spec__ = importlib.machinery.ModuleSpec("matcha.utils", None, is_package=True)
        mu.__path__ = [str(COSYVOICE_TOOLS_DIR / "third_party" / "Matcha-TTS" / "matcha" / "utils")]  # type: ignore[attr-defined]
        mp = types.ModuleType("matcha.utils.pylogger")
        mp.__spec__ = importlib.machinery.ModuleSpec("matcha.utils.pylogger", None)
        mp.get_pylogger = lambda name="matcha": logging.getLogger(name)  # type: ignore[attr-defined]
        mu.pylogger = mp  # type: ignore[attr-defined]
        sys.modules["matcha.utils"] = mu
        sys.modules["matcha.utils.pylogger"] = mp


def _patch_cosyvoice_load_wav() -> None:
    """Подменяет load_wav, чинит Qwen2Encoder с transformers 4.57+ и ускоряет декодирование CosyVoice3."""
    import torch
    import cosyvoice.cli.frontend as cv_frontend
    import cosyvoice.cli.model as cv_model
    import cosyvoice.llm.llm as cv_llm
    import cosyvoice.utils.file_utils as cv_file_utils

    def _safe_load_wav(wav: Any, target_sr: int, min_sr: int = 16000) -> Any:
        if torch.is_tensor(wav):
            speech = wav.detach().cpu().to(dtype=torch.float32)
            if speech.ndim == 1:
                speech = speech.unsqueeze(0)
            return speech
        data, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        mono = to_mono_float32(data)
        if sr != target_sr:
            if sr < min_sr:
                raise ValueError(f"Частота сэмпла {sr} Гц ниже минимальной {min_sr} Гц")
            mono, _ = resample_audio(mono, sr, target_sr)
        return torch.from_numpy(mono.copy()).unsqueeze(0)

    def _fixed_forward_one_step(self_enc: Any, xs: Any, masks: Any, cache: Any = None) -> tuple[Any, Any]:
        # Вызываем backbone Qwen2Model напрямую (без lm_head 152k и без output_hidden_states=True),
        # отбрасывая фиктивную маску на шагах авторегрессии (cache != None, batch=1).
        input_masks = None
        if masks is not None:
            cand = masks[:, -1, :]
            if cache is None:
                if not bool(cand.all()):
                    input_masks = cand
            else:
                past_len = cache.get_seq_length() if hasattr(cache, "get_seq_length") else cache[0][0].shape[2]
                total_len = int(past_len) + int(xs.shape[1])
                if cand.shape[1] == total_len and not bool(cand.all()):
                    input_masks = cand
        outs = self_enc.model.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            use_cache=True,
            return_dict=True,
            past_key_values=cache,
        )
        return outs.last_hidden_state, outs.past_key_values

    def _fast_model_load(self_m: Any, llm_model: str, flow_model: str, hift_model: str) -> None:
        # Low-VRAM загрузка: читаем state_dict в CPU RAM, выкидываем неиспользуемую lm_head (545 МБ FP32),
        # переводим LLM и Flow в FP16 до переноса на CUDA — пик VRAM снижается с 3 716 МБ до ~1 780 МБ,
        # исключая вытеснение весов в оперативную память Windows WDDM.
        llm_sd = torch.load(llm_model, map_location="cpu", weights_only=True)
        self_m.llm.load_state_dict(llm_sd, strict=True)
        del llm_sd
        if self_m.fp16 and torch.cuda.is_available():
            if hasattr(self_m.llm, "llm") and hasattr(self_m.llm.llm, "model") and hasattr(self_m.llm.llm.model, "lm_head"):
                self_m.llm.llm.model.lm_head = torch.nn.Identity()
            self_m.llm.half()
        self_m.llm.to(self_m.device).eval()

        flow_sd = torch.load(flow_model, map_location="cpu", weights_only=True)
        self_m.flow.load_state_dict(flow_sd, strict=True)
        del flow_sd
        if self_m.fp16 and torch.cuda.is_available():
            self_m.flow.half()
        self_m.flow.to(self_m.device).eval()

        hift_raw = torch.load(hift_model, map_location="cpu", weights_only=True)
        hift_sd = {k.replace("generator.", ""): v for k, v in hift_raw.items()}
        del hift_raw
        self_m.hift.load_state_dict(hift_sd, strict=True)
        del hift_sd
        self_m.hift.to(self_m.device).eval()

    @torch.inference_mode()
    def _fast_qwen_inference(
        self_lm: Any,
        text: torch.Tensor,
        text_len: torch.Tensor,
        prompt_text: torch.Tensor,
        prompt_text_len: torch.Tensor,
        prompt_speech_token: torch.Tensor,
        prompt_speech_token_len: torch.Tensor,
        embedding: torch.Tensor,
        sampling: int = 25,
        max_token_text_ratio: float = 20,
        min_token_text_ratio: float = 2,
        uuid: str = "",
    ):
        device = text.device
        raw_text_len = int(text_len.item()) if text_len.numel() == 1 else int(text.shape[1])
        text = torch.concat([prompt_text, text], dim=1)
        text_len = text_len + prompt_text_len
        text_emb = self_lm.llm.model.model.embed_tokens(text)
        if self_lm.__class__.__name__ == "CosyVoice3LM":
            assert 151646 in text, "<|endofprompt|> not detected in CosyVoice3 text or prompt_text, check your input!"
            sos_emb = self_lm.speech_embedding.weight[self_lm.sos].reshape(1, 1, -1)
            task_id_emb = self_lm.speech_embedding.weight[self_lm.task_id].reshape(1, 1, -1)
        elif self_lm.__class__.__name__ == "Qwen2LM":
            sos_emb = self_lm.llm_embedding.weight[self_lm.sos].reshape(1, 1, -1)
            task_id_emb = self_lm.llm_embedding.weight[self_lm.task_id].reshape(1, 1, -1)
        else:
            raise ValueError(f"Unsupported LM class: {self_lm.__class__.__name__}")
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self_lm.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self_lm.llm_input_size, dtype=text_emb.dtype).to(device)
        lm_input = torch.concat([sos_emb, text_emb, task_id_emb, prompt_speech_token_emb], dim=1)

        min_len = int(raw_text_len * min_token_text_ratio)
        raw_max_len = int(raw_text_len * max_token_text_ratio)
        # Ограничиваем потолок генерации для русского BPE, чтобы при редком пропуске EOS цикл
        # не прокручивал 1500+ лишних шагов (~30 с вместо 6–10 с).
        safe_max_len = min(raw_max_len, max(65, int(raw_text_len * 8.0)), 520)

        for token in self_lm.inference_wrapper(lm_input, sampling, min_len, safe_max_len, uuid):
            yield token

    @torch.inference_mode()
    def _fast_qwen_inference_wrapper(
        self_lm: Any,
        lm_input: torch.Tensor,
        sampling: int,
        min_len: int,
        max_len: int,
        uuid: str,
    ):
        if hasattr(self_lm, "vllm"):
            for tok in _ORIG_INFERENCE_WRAPPER(self_lm, lm_input, sampling, min_len, max_len, uuid):
                yield tok
            return

        cancel_cb = getattr(_STUDIO_TLS, "cancel_check", None)

        # Быстрый путь: StaticCache + CUDAGraph (~5.6 мс/токен вместо ~30 мс/токен).
        if lm_input.is_cuda and lm_input.dtype == torch.float16:
            cg_dec = getattr(self_lm, "_reederfb_cg_decoder", None)
            if cg_dec is None:
                try:
                    cg_dec = _QwenCudaGraphDecoder(self_lm, max_cache_len=_STATIC_CACHE_MAX_LEN)
                    logger.info("CUDAGraph-ускоритель Qwen2 для CosyVoice3 успешно захвачен")
                except Exception as exc:
                    cg_dec = False
                    logger.warning("Не удалось инициализировать CUDAGraph для CosyVoice3, откат на eager: %s", exc)
                self_lm._reederfb_cg_decoder = cg_dec
            if cg_dec and cg_dec.can_run(lm_input, max_len):
                for tok in cg_dec.decode_steps(lm_input, sampling, min_len, max_len, cancel_cb):
                    yield tok
                return

        out_tokens: list[int] = []
        cache = None
        for i in range(max_len):
            if (i & 7) == 0 and cancel_cb is not None and cancel_cb():
                break
            # При cache != None forward_one_step отбрасывает маску, поэтому не создаём CUDA-маску на каждом шаге.
            step_mask = (
                torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]), device=lm_input.device, dtype=torch.bool))
                if cache is None
                else None
            )
            y_pred, cache = self_lm.llm.forward_one_step(
                lm_input,
                masks=step_mask,
                cache=cache,
            )
            logp = self_lm.llm_decoder(y_pred[:, -1]).float().log_softmax(dim=-1)
            top_ids = self_lm.sampling_ids(
                logp.squeeze(dim=0),
                out_tokens,
                sampling,
                ignore_eos=(i < min_len),
            )
            if top_ids in self_lm.stop_token_ids:
                break
            yield top_ids
            out_tokens.append(top_ids)
            lm_input = self_lm.speech_embedding.weight[top_ids].reshape(1, 1, -1)

    _ORIG_INFERENCE_WRAPPER = getattr(cv_llm.Qwen2LM, "_reederfb_orig_wrapper", None)
    if _ORIG_INFERENCE_WRAPPER is None:
        _ORIG_INFERENCE_WRAPPER = cv_llm.Qwen2LM.inference_wrapper
        cv_llm.Qwen2LM._reederfb_orig_wrapper = _ORIG_INFERENCE_WRAPPER

    _ORIG_COSY2_TTS = getattr(cv_model.CosyVoice2Model, "_reederfb_orig_tts", None)
    if _ORIG_COSY2_TTS is None:
        _ORIG_COSY2_TTS = cv_model.CosyVoice2Model.tts
        cv_model.CosyVoice2Model._reederfb_orig_tts = _ORIG_COSY2_TTS

    def _fast_cosy2_tts(self_m: Any, *args: Any, **kwargs: Any):
        # Временно глушим torch.cuda.empty_cache() внутри CosyVoice2Model.tts на каждом сегменте:
        # вызов empty_cache() после каждой фразы разрушает пул аллокатора CUDA и даёт просадки.
        orig_empty = torch.cuda.empty_cache
        cnt = int(getattr(_STUDIO_TLS, "phrases_since_gc", 0)) + 1
        _STUDIO_TLS.phrases_since_gc = cnt
        should_flush = (cnt % _CUDA_CLEAR_INTERVAL) == 0
        if not should_flush and torch.cuda.is_available():
            torch.cuda.empty_cache = lambda: None
        try:
            for item in _ORIG_COSY2_TTS(self_m, *args, **kwargs):
                yield item
        finally:
            torch.cuda.empty_cache = orig_empty

    _ORIG_TOKEN2WAV = getattr(cv_model.CosyVoice2Model, "_reederfb_orig_token2wav", None)
    if _ORIG_TOKEN2WAV is None:
        _ORIG_TOKEN2WAV = cv_model.CosyVoice2Model.token2wav
        cv_model.CosyVoice2Model._reederfb_orig_token2wav = _ORIG_TOKEN2WAV

    def _safe_token2wav(self_m: Any, *args: Any, **kwargs: Any):
        # Защита от пустого или слишком короткого выхода фонового потока llm_job (или досрочной отмены):
        # свёртка f0_predictor в HiFi-GAN имеет kernel_size=4 и падает RuntimeError на < 4 токенах.
        tok = kwargs.get("token")
        if tok is None and args:
            tok = args[0]
        tok_len = int(tok.shape[-1]) if (tok is not None and hasattr(tok, "shape") and tok.ndim >= 1) else 0
        if tok is None or tok_len < 4:
            logger.warning(
                "Пропуск token2wav CosyVoice3: недостаточно речевых токенов (%d < 4, возможен сбой llm_job или отмена)",
                tok_len,
            )
            return torch.zeros((1, 0), dtype=torch.float32)
        return _ORIG_TOKEN2WAV(self_m, *args, **kwargs)

    cv_file_utils.load_wav = _safe_load_wav
    cv_frontend.load_wav = _safe_load_wav
    cv_model.CosyVoiceModel.load = _fast_model_load
    cv_llm.Qwen2Encoder.forward_one_step = _fixed_forward_one_step
    cv_llm.Qwen2LM.inference = _fast_qwen_inference
    cv_llm.Qwen2LM.inference_wrapper = _fast_qwen_inference_wrapper
    cv_model.CosyVoice2Model.tts = _fast_cosy2_tts
    cv_model.CosyVoice2Model.token2wav = _safe_token2wav


def _decode_uploaded_audio(audio_bytes: bytes, filename: str, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    """Декодирует загруженный пользовательский эталон голоса (.wav/.flac/.ogg/.mp3/.m4a) в моно 24 кГц."""
    if not audio_bytes:
        raise ValueError("Файл аудио-эталона пуст.")
    try:
        with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
            sr = int(f.samplerate)
            data = f.read(dtype="float32", always_2d=False)
        mono = to_mono_float32(data)
        return resample_audio(mono, sr, target_sr)
    except Exception:
        # Фолбэк через PyAV для mp3/m4a/aac.
        import av

        chunks: list[np.ndarray] = []
        src_sr = target_sr
        with av.open(io.BytesIO(audio_bytes)) as container:
            stream = container.streams.audio[0]
            src_sr = int(stream.rate or target_sr)
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                chunks.append(to_mono_float32(arr))
        if not chunks:
            raise ValueError(f"Не удалось декодировать аудиофайл {filename}.")
        mono = np.concatenate(chunks)
        return resample_audio(mono, src_sr, target_sr)


class StudioCosyVoiceEngine:
    """Потокобезопасный менеджер студийного TTS Fun-CosyVoice3-0.5B (Apache-2.0, Windows CUDA)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Any = None
        self._registered_spks: set[str] = set()
        self._auto_refs_dir = COSYVOICE_MODEL_DIR / "auto_refs"
        self._spk_cache_dir = COSYVOICE_MODEL_DIR / "spk_cache"

    def is_installed(self) -> bool:
        """Проверяет, установлены ли код tools/cosyvoice и веса models/cosyvoice3/llm.pt."""
        return (
            (COSYVOICE_TOOLS_DIR / "cosyvoice" / "cli" / "cosyvoice.py").is_file()
            and (COSYVOICE_MODEL_DIR / "cosyvoice3.yaml").is_file()
            and (COSYVOICE_MODEL_DIR / "llm.pt").is_file()
            and (COSYVOICE_MODEL_DIR / "flow.pt").is_file()
            and (COSYVOICE_MODEL_DIR / "hift.pt").is_file()
        )

    def get_status(self) -> dict[str, Any]:
        """Возвращает состояние готовности студийного TTS CosyVoice 3.0 и ASR-верификатора."""
        return {
            "installed": self.is_installed(),
            "loaded": self._model is not None,
            "model_dir": str(COSYVOICE_MODEL_DIR),
            "license": "Apache-2.0",
            "studio_voices_count": len(self.list_studio_voices()),
            "asr": shared_asr_verifier.get_status(),
        }

    # --------------------------------------------------------------------------
    # Управление библиотекой живых эталонов голосов (data/studio_voices/)
    # --------------------------------------------------------------------------

    def list_studio_voices(self) -> list[dict[str, Any]]:
        """Возвращает список загруженных пользовательских эталонов голосов для CosyVoice 3.0."""
        ensure_directories()
        STUDIO_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, Any]] = []
        for meta_path in sorted(STUDIO_VOICES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                vid = str(data.get("id") or meta_path.stem)
                wav_path = STUDIO_VOICES_DIR / f"{vid}.wav"
                if not wav_path.is_file():
                    continue
                items.append(
                    {
                        "id": vid,
                        "speaker_id": f"studio:{vid}",
                        "name": str(data.get("name") or vid),
                        "gender": str(data.get("gender") or "female"),
                        "prompt_text": str(data.get("prompt_text") or ""),
                        "duration_sec": float(data.get("duration_sec") or 0.0),
                        "created_at": str(data.get("created_at") or ""),
                    }
                )
            except (OSError, json.JSONDecodeError):
                continue
        return items

    def list_speaker_options(self) -> list[dict[str, str]]:
        """Возвращает студийные эталоны в формате общего списка дикторов reederFB."""
        return [
            {
                "id": v["speaker_id"],
                "gender": v["gender"],
                "name": f"{v['name']} (Студия · CosyVoice3)",
                "hint": f"Клонированный студийный эталон ({v['duration_sec']:.1f} с, Apache-2.0).",
            }
            for v in self.list_studio_voices()
        ]

    def save_studio_voice(
        self,
        *,
        name: str,
        gender: str,
        audio_bytes: bytes,
        filename: str,
        prompt_text: str = "",
    ) -> dict[str, Any]:
        """Сохраняет 5–15 сек голосовой эталон и автоматически распознаёт его текст через GigaAM-v3-CTC."""
        ensure_directories()
        STUDIO_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        mono, sr = _decode_uploaded_audio(audio_bytes, filename, target_sr=24000)
        mono = trim_silence(mono, sr, threshold_db=-40.0, pad_ms=80)
        if mono.size < int(sr * 1.5):
            raise ValueError("Запись слишком короткая (нужно минимум 2 секунды чистой речи).")
        # Обрезаем до оптимальных 15 секунд (требование CosyVoice3 <= 30 с, оптимум 6–12 с).
        max_samples = int(sr * 15.0)
        if mono.size > max_samples:
            mono = mono[:max_samples]

        clean_prompt = (prompt_text or "").strip()
        if not clean_prompt and shared_asr_verifier.is_available():
            try:
                clean_prompt = shared_asr_verifier.transcribe(mono, sr)
            except Exception:
                clean_prompt = ""

        vid = f"sv_{uuid.uuid4().hex[:8]}"
        wav_path = STUDIO_VOICES_DIR / f"{vid}.wav"
        dur = save_wav_file(wav_path, mono, sr)
        safe_gender = "male" if (gender or "").lower() == "male" else "female"
        meta = {
            "id": vid,
            "speaker_id": f"studio:{vid}",
            "name": (name or Path(filename).stem).strip()[:48],
            "gender": safe_gender,
            "prompt_text": clean_prompt,
            "duration_sec": dur,
            "created_at": datetime.now().isoformat(),
        }
        (STUDIO_VOICES_DIR / f"{vid}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return meta

    def delete_studio_voice(self, voice_id: str) -> None:
        """Удаляет пользовательский студийный эталон голоса."""
        safe = _SAFE_ID_RE.sub("", voice_id or "").replace("studio:", "")
        if not safe:
            return
        for ext in (".wav", ".json"):
            p = STUDIO_VOICES_DIR / f"{safe}{ext}"
            p.unlink(missing_ok=True)
        cache_p = self._spk_cache_path(f"studio:{safe}")
        cache_p.unlink(missing_ok=True)
        with self._lock:
            self._registered_spks.discard(f"studio:{safe}")

    def _spk_cache_path(self, spk_key: str) -> Path:
        """Возвращает путь к дисковому кэшу эмбеддингов спикера spk2info."""
        safe = _SAFE_ID_RE.sub("_", spk_key or "spk")
        return self._spk_cache_dir / f"{safe}.pt"

    def _ensure_speaker_registered(self, model: Any, spk_key: str, ref_wav: Path, prompt_text: str) -> None:
        """Регистрирует акустический профиль спикера, используя дисковый кэш spk_cache (<5 мс)."""
        if spk_key in self._registered_spks and spk_key in model.frontend.spk2info:
            return

        import torch

        eff_prompt = prompt_text or _AUTO_REF_TEXT
        wav_mtime = ref_wav.stat().st_mtime_ns if ref_wav.is_file() else 0
        cache_path = self._spk_cache_path(spk_key)

        if cache_path.is_file():
            try:
                payload = torch.load(str(cache_path), map_location="cpu", weights_only=True)
                if (
                    isinstance(payload, dict)
                    and payload.get("mtime_ns") == wav_mtime
                    and payload.get("prompt_text") == eff_prompt
                    and isinstance(payload.get("spk_info"), dict)
                ):
                    target_dev = next(model.model.flow.parameters()).device
                    flow_dtype = next(model.model.flow.parameters()).dtype
                    restored: dict[str, Any] = {}
                    for k, v in payload["spk_info"].items():
                        if torch.is_tensor(v):
                            if v.is_floating_point():
                                restored[k] = v.to(device=target_dev, dtype=flow_dtype)
                            else:
                                restored[k] = v.to(device=target_dev)
                        else:
                            restored[k] = v
                    model.frontend.spk2info[spk_key] = restored
                    self._registered_spks.add(spk_key)
                    return
            except Exception as exc:
                logger.warning("Не удалось загрузить spk_cache '%s' (%s), пересчитываем профиль", spk_key, exc)

        full_prompt = f"You are a helpful assistant.<|endofprompt|>{eff_prompt}"
        model.add_zero_shot_spk(full_prompt, str(ref_wav), spk_key)
        self._registered_spks.add(spk_key)

        try:
            self._spk_cache_dir.mkdir(parents=True, exist_ok=True)
            raw_info = model.frontend.spk2info.get(spk_key)
            if isinstance(raw_info, dict):
                cpu_info = {
                    k: (v.detach().cpu() if torch.is_tensor(v) else v)
                    for k, v in raw_info.items()
                }
                tmp_path = cache_path.with_suffix(".tmp")
                torch.save(
                    {"mtime_ns": wav_mtime, "prompt_text": eff_prompt, "spk_info": cpu_info},
                    str(tmp_path),
                )
                tmp_path.replace(cache_path)
        except Exception as exc:
            logger.warning("Не удалось сохранить spk_cache '%s': %s", spk_key, exc)

    # --------------------------------------------------------------------------
    # Загрузка / выгрузка модели CosyVoice 3.0 (управление 8 ГБ VRAM)
    # --------------------------------------------------------------------------

    def ensure_loaded(self) -> Any:
        """Лениво загружает Fun-CosyVoice3-0.5B в FP16 на RTX 4070 CUDA."""
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.is_installed():
                raise RuntimeError(
                    "Студийный движок Fun-CosyVoice3-0.5B не установлен "
                    f"(ожидаются tools/cosyvoice и {COSYVOICE_MODEL_DIR})."
                )
            with CUDA_LOCK:
                _install_cosyvoice_shims()
                import torch

                from cosyvoice.cli.cosyvoice import CosyVoice3

                _patch_cosyvoice_load_wav()
                use_fp16 = bool(torch.cuda.is_available())
                t0 = time.perf_counter()
                self._model = CosyVoice3(model_dir=str(COSYVOICE_MODEL_DIR), fp16=use_fp16)
                vram_mb = 0.0
                if use_fp16:
                    torch.cuda.empty_cache()
                    vram_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
                self._registered_spks.clear()
                logger.info(
                    "Модель CosyVoice 3.0 загружена за %.2f с (%s, VRAM=%.0f МБ)",
                    time.perf_counter() - t0,
                    "CUDA FP16" if use_fp16 else "CPU FP32",
                    vram_mb,
                )
                return self._model

    def unload(self) -> None:
        """Полностью выгружает Fun-CosyVoice3-0.5B и CUDAGraph-кэши из видеопамяти RTX 4070 и RAM."""
        with self._lock:
            if self._model is not None:
                with CUDA_LOCK:
                    try:
                        lm = getattr(getattr(self._model, "model", None), "llm", None)
                        if lm is not None and hasattr(lm, "_reederfb_cg_decoder"):
                            delattr(lm, "_reederfb_cg_decoder")
                    except Exception:
                        pass
                    self._model = None
                    self._registered_spks.clear()
                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                logger.info("Модель CosyVoice 3.0 выгружена из VRAM и RAM")

    def _resolve_reference(
        self,
        speaker: str,
        fallback_synth_fn: Callable[[str, str], tuple[np.ndarray, int]] | None = None,
    ) -> tuple[str, Path, str]:
        """Возвращает (spk_cache_key, wav_path, prompt_text) для studio:, Silero или ONNX-голоса."""
        spk = (speaker or "ru_ekaterina").strip()
        if spk.startswith("studio:"):
            vid = spk.split(":", 1)[1]
            wav_path = STUDIO_VOICES_DIR / f"{vid}.wav"
            meta_path = STUDIO_VOICES_DIR / f"{vid}.json"
            if not wav_path.is_file():
                raise FileNotFoundError(f"Студийный голосовой эталон не найден: {spk}")
            prompt_text = ""
            if meta_path.is_file():
                try:
                    prompt_text = str(json.loads(meta_path.read_text(encoding="utf-8")).get("prompt_text") or "")
                except Exception:
                    prompt_text = ""
            return spk, wav_path, prompt_text

        # Автоматически кэшируем 6-секундный эталон встроенного голоса Silero / ONNX VITS.
        safe_key = _SAFE_ID_RE.sub("_", spk)
        self._auto_refs_dir.mkdir(parents=True, exist_ok=True)
        ref_wav = self._auto_refs_dir / f"{safe_key}.wav"
        if not ref_wav.is_file():
            if fallback_synth_fn is None:
                raise RuntimeError(f"Нет генератора авто-эталона для спикера {spk}.")
            raw, sr = fallback_synth_fn(_AUTO_REF_TEXT, spk)
            if raw.size == 0:
                raise RuntimeError(f"Не удалось создать авто-эталон для спикера {spk}.")
            mono, sr24 = resample_audio(to_mono_float32(raw), sr, 24000)
            save_wav_file(ref_wav, mono, sr24)
        return f"auto:{safe_key}", ref_wav, _AUTO_REF_TEXT

    def synthesize_raw(
        self,
        *,
        text: str,
        speaker: str = "ru_ekaterina",
        emotion: str = "neutral",
        silero_rate: str = "medium",
        seed: int | None = None,
        fallback_synth_fn: Callable[[str, str], tuple[np.ndarray, int]] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Синтезирует один речевой сегмент через Fun-CosyVoice3-0.5B с кэшем спикера и эмоцией."""
        clean_text = (text or "").replace("+", "").strip()
        if not clean_text or not re.search(r"[А-Яа-яЁёA-Za-z0-9]", clean_text):
            return np.zeros(0, dtype=np.float32), 24000, 0.0

        spk_key, ref_wav, prompt_text = self._resolve_reference(speaker, fallback_synth_fn)
        emo = (emotion or "neutral").strip().lower()
        speed = _rate_to_speed_float(silero_rate)

        with self._lock, CUDA_LOCK:
            model = self.ensure_loaded()
            import torch

            if seed is not None:
                seed_i = int(seed)
                random.seed(seed_i)
                np.random.seed(seed_i)
                torch.manual_seed(seed_i)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed_i)

            started = time.perf_counter()
            chunks: list[np.ndarray] = []

            # Регистрируем или мгновенно подгружаем с диска акустический профиль спикера.
            self._ensure_speaker_registered(model, spk_key, ref_wav, prompt_text)

            prev_cancel = getattr(_STUDIO_TLS, "cancel_check", None)
            _STUDIO_TLS.cancel_check = cancel_check
            try:
                if emo != "neutral" and emo in _COSYVOICE3_EMOTION_INSTRUCT:
                    instruct = _COSYVOICE3_EMOTION_INSTRUCT[emo]
                    # Используем закэшированный профиль голоса из spk2info, подменяя только текстовую
                    # инструкцию стиля и убирая llm_prompt_speech_token (эквивалент frontend_instruct2).
                    cached_info = model.frontend.spk2info[spk_key]
                    text_tok, text_len = model.frontend._extract_text_token(clean_text)
                    inst_tok, inst_len = model.frontend._extract_text_token(instruct)
                    model_input = {
                        **cached_info,
                        "text": text_tok,
                        "text_len": text_len,
                        "prompt_text": inst_tok,
                        "prompt_text_len": inst_len,
                    }
                    model_input.pop("llm_prompt_speech_token", None)
                    model_input.pop("llm_prompt_speech_token_len", None)
                    gen = model.model.tts(**model_input, stream=False, speed=speed)
                else:
                    gen = model.inference_zero_shot(
                        clean_text,
                        "",
                        "",
                        zero_shot_spk_id=spk_key,
                        stream=False,
                        speed=speed,
                        text_frontend=False,
                    )

                with torch.inference_mode():
                    for out in gen:
                        if cancel_check is not None and cancel_check():
                            break
                        speech = out.get("tts_speech")
                        if speech is not None:
                            arr = speech.detach().cpu().numpy().astype(np.float32)
                            chunks.append(to_mono_float32(arr))
            finally:
                _STUDIO_TLS.cancel_check = prev_cancel

            elapsed = round(time.perf_counter() - started, 3)
            sr = int(getattr(model, "sample_rate", 24000))
            if not chunks:
                return np.zeros(0, dtype=np.float32), sr, elapsed
            return np.concatenate(chunks), sr, elapsed

    def _synthesize_verified_single(
        self,
        *,
        text: str,
        speaker: str,
        emotion: str,
        silero_rate: str,
        asr_mode: str,
        max_retries: int,
        fallback_synth_fn: Callable[[str, str], tuple[np.ndarray, int]] | None,
        cancel_check: Callable[[], bool] | None = None,
        pause_wait: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        """Синтезирует и проверяет один компактный фрагмент (до ~220 симв.) с ретраями и фолбэком."""
        rate_mult = _rate_to_speed_float(silero_rate)
        last_audio = np.zeros(0, dtype=np.float32)
        last_sr = 24000
        last_ver = AsrVerificationResult(ok=False, stage=0)

        total_attempts = max(1, int(max_retries) + 1)
        for attempt in range(total_attempts):
            if pause_wait is not None:
                pause_wait()
            if cancel_check is not None and cancel_check():
                return np.zeros(0, dtype=np.float32), last_sr, {
                    "engine": "cancelled",
                    "attempts": attempt,
                    "verified": False,
                    "stage": 0,
                    "wer": None,
                    "fallback_used": False,
                    "reason": "cancelled",
                }
            seed = 1007 + attempt * 7919
            try:
                wav, sr, _ = self.synthesize_raw(
                    text=text,
                    speaker=speaker,
                    emotion=emotion,
                    silero_rate=silero_rate,
                    seed=seed,
                    fallback_synth_fn=fallback_synth_fn,
                    cancel_check=cancel_check,
                )
            except Exception as exc:
                reason = f"сбой генерации: {type(exc).__name__}: {exc}"
                logger.warning(
                    "Сбой генерации CosyVoice3 (попытка %d/%d, speaker=%s): %s",
                    attempt + 1,
                    total_attempts,
                    speaker,
                    reason,
                )
                last_ver = AsrVerificationResult(ok=False, stage=0, reason=reason)
                continue
            if cancel_check is not None and cancel_check():
                return np.zeros(0, dtype=np.float32), sr, {
                    "engine": "cancelled",
                    "attempts": attempt + 1,
                    "verified": False,
                    "stage": 0,
                    "wer": None,
                    "fallback_used": False,
                    "reason": "cancelled",
                }
            last_audio, last_sr = wav, sr
            ver = shared_asr_verifier.verify_segment(
                wav,
                sr,
                expected_text=text,
                mode=asr_mode,
                rate_mult=rate_mult,
            )
            last_ver = ver
            if ver.ok and wav.size > 0:
                return (
                    wav,
                    sr,
                    {
                        "engine": "cosyvoice3",
                        "attempts": attempt + 1,
                        "verified": True,
                        "stage": ver.stage,
                        "wer": ver.wer,
                        "fallback_used": False,
                        "reason": "",
                    },
                )
            logger.warning(
                "Попытка %d/%d CosyVoice3 (%s) отклонена ASR: %s (wer=%s, cer=%s, text=%r)",
                attempt + 1,
                total_attempts,
                speaker,
                ver.reason or "пустое аудио",
                ver.wer,
                ver.cer,
                text[:60],
            )

        # Все попытки не прошли ASR-контроль: делаем безопасный фолбэк на Silero/ONNX (если доступен).
        if fallback_synth_fn is not None and not (speaker or "").startswith("studio:"):
            fb_wav, fb_sr = fallback_synth_fn(text, speaker)
            if fb_wav.size > 0:
                logger.warning(
                    "Все %d попытки CosyVoice3 не прошли ASR, выполнен фолбэк на '%s' (%s)",
                    total_attempts,
                    speaker,
                    last_ver.reason,
                )
                return (
                    fb_wav,
                    fb_sr,
                    {
                        "engine": "fallback",
                        "attempts": total_attempts,
                        "verified": False,
                        "stage": last_ver.stage,
                        "wer": last_ver.wer,
                        "fallback_used": True,
                        "reason": last_ver.reason,
                    },
                )

        return (
            last_audio,
            last_sr,
            {
                "engine": "cosyvoice3",
                "attempts": total_attempts,
                "verified": False,
                "stage": last_ver.stage,
                "wer": last_ver.wer,
                "fallback_used": False,
                "reason": last_ver.reason,
            },
        )

    def synthesize_verified(
        self,
        *,
        text: str,
        speaker: str = "ru_ekaterina",
        emotion: str = "neutral",
        silero_rate: str = "medium",
        asr_mode: str = "fast",
        max_retries: int = 1,
        fallback_synth_fn: Callable[[str, str], tuple[np.ndarray, int]] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        pause_wait: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        """Студийный синтез абзаца с разбиением на предложения, 2-ступенчатой ASR-проверкой и авто-фолбэком.

        Возвращает `(audio, sr, meta)` где `meta` содержит:
        `engine: 'cosyvoice3' | 'fallback'`, `attempts`, `verified`, `fallback_used`, `reason`, `elapsed_sec`.
        """
        started = time.perf_counter()
        sentences = _split_studio_sentences(text, max_chars=220)
        if not sentences:
            return np.zeros(0, dtype=np.float32), 24000, {
                "engine": "cosyvoice3",
                "attempts": 0,
                "verified": True,
                "stage": 0,
                "wer": None,
                "fallback_used": False,
                "reason": "",
                "elapsed_sec": 0.0,
                "sentences_count": 0,
            }

        if len(sentences) == 1:
            wav, sr, meta = self._synthesize_verified_single(
                text=sentences[0],
                speaker=speaker,
                emotion=emotion,
                silero_rate=silero_rate,
                asr_mode=asr_mode,
                max_retries=max_retries,
                fallback_synth_fn=fallback_synth_fn,
                cancel_check=cancel_check,
                pause_wait=pause_wait,
            )
            meta["elapsed_sec"] = round(time.perf_counter() - started, 3)
            meta["sentences_count"] = 1
            return wav, sr, meta

        out_sr = 24000
        parts: list[np.ndarray] = []
        total_attempts = 0
        any_fallback = False
        all_verified = True
        last_reason = ""
        wer_values: list[float] = []
        max_stage = 0

        for idx, sent in enumerate(sentences):
            if pause_wait is not None:
                pause_wait()
            if cancel_check is not None and cancel_check():
                return np.zeros(0, dtype=np.float32), out_sr, {
                    "engine": "cancelled",
                    "attempts": total_attempts,
                    "verified": False,
                    "stage": max_stage,
                    "wer": None,
                    "fallback_used": any_fallback,
                    "reason": "cancelled",
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "sentences_count": len(sentences),
                }
            wav, sr, meta = self._synthesize_verified_single(
                text=sent,
                speaker=speaker,
                emotion=emotion,
                silero_rate=silero_rate,
                asr_mode=asr_mode,
                max_retries=max_retries,
                fallback_synth_fn=fallback_synth_fn,
                cancel_check=cancel_check,
                pause_wait=pause_wait,
            )
            if meta.get("engine") == "cancelled":
                return np.zeros(0, dtype=np.float32), out_sr, {
                    **meta,
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "sentences_count": len(sentences),
                }
            if wav.size > 0:
                if sr != out_sr:
                    wav, _ = resample_audio(to_mono_float32(wav), sr, out_sr)
                parts.append(wav)
                if idx + 1 < len(sentences):
                    parts.append(np.zeros(int(out_sr * 0.18), dtype=np.float32))
            total_attempts += int(meta.get("attempts", 1))
            max_stage = max(max_stage, int(meta.get("stage", 0)))
            if meta.get("wer") is not None:
                wer_values.append(float(meta["wer"]))
            if meta.get("fallback_used"):
                any_fallback = True
            if not meta.get("verified"):
                all_verified = False
                if meta.get("reason"):
                    last_reason = str(meta["reason"])

        combined = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        avg_wer = round(sum(wer_values) / len(wer_values), 4) if wer_values else None
        return (
            combined,
            out_sr,
            {
                "engine": "fallback" if (any_fallback and not all_verified) else "cosyvoice3",
                "attempts": max(1, total_attempts - len(sentences) + 1),
                "verified": all_verified,
                "stage": max_stage,
                "wer": avg_wer,
                "fallback_used": any_fallback,
                "reason": last_reason,
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "sentences_count": len(sentences),
            },
        )


# Глобальный экземпляр студийного движка для Windows-бэкенда.
studio_engine = StudioCosyVoiceEngine()
