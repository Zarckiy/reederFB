"""Экспорт офлайн-модели Silero TTS v5 (v5_cis_base_nostress.jit) в чистый ONNX-граф.

Зачем нужен этот скрипт:
- На Android мы отказываемся от `org.pytorch:pytorch_android:2.1.0` (`libpytorch_jni.so`),
  который собран с выравниванием ELF 4 КБ и не проходит требование Google Play 16 КБ.
- Весь инференс (и Silero v5, и дополнительные ONNX-голоса) переводится на единый рантайм
  `com.microsoft.onnxruntime:onnxruntime-android:1.23.2` (MIT, 16 КБ ELF OK).
- Оригинальный TorchScript содержит `MultiheadAttention` со служебным fastpath-ветвлением
  (`prim::If`, `aten::is_autocast_enabled`), динамический `repeat_interleave`,
  `aten::index_put_` и комплексный `torch.fft.irfft` внутри `istft`.
- Поэтому скрипт реконструирует точную эквивалентную архитектуру на чистых модулях PyTorch
  (без `ScriptModule`, без мёртвых веток и без `prim::If`), переносит все веса и буферы
  из `v5_cis_base_nostress.jit`, заменяет `irfft + fold` на математически эквивалентный
  вещественный `F.conv_transpose1d` и экспортирует чистый динамический ONNX-граф.

Запуск:
    .venv\\Scripts\\python.exe scripts\\export_silero_to_onnx.py
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

# Точная таблица символов официального пакета Silero v5_cis_base_nostress.jit
# (должна полностью совпадать с SileroJitEngine.java).
SYMBOLS = (
    "|||!'+,-.:;?hабвгдежзийклмнопрстуфхцчшщъыьэюяёєіїјўґғҕҗҙқҝҡңҥҫүұҳҷҹһӑӗәӝӟӣӥӧөӯӱӳӵӏ—… "
)
SYMBOL_TO_ID: Dict[str, int] = {ch: idx for idx, ch in enumerate(SYMBOLS)}

# Набор тестовых дикторов (индексы совпадают с SileroJitEngine.java).
TEST_SPEAKERS: List[Tuple[str, int]] = [
    ("ru_ekaterina", 28),
    ("ru_alexandr", 22),
    ("ru_dmitriy", 26),
    ("ru_marat", 34),
]

# Набор русских фраз разной длины для проверки численной эквивалентности и RTF.
TEST_PHRASES: List[str] = [
    "Прив+ет.",
    "Дверь т+ихо скри+пнула, и в к+омнату вош+ёл ст+арый ч+еловек.",
    "Пров+ерка экв+ивалентности р+усской офл+айн-мод+ели Silero п+осле перех+ода на еди+ный р+антайм ONNX.",
    "Он посмотр+ел на час+ы, пот+ом в окн+о, где м+едленно па+дал п+ервый сн+ег, и произнёс: — Пора+ идти+.",
    (
        "В т+ишине библиот+еки сл+ышен был т+олько л+ёгкий ш+елест стран+иц и р+овное дых+ание "
        "уст+авшего пут+ешественника, кот+орый након+ец дош+ёл до п+ервой глав+ы ста+ринной кн+иги."
    ),
]


def encode_text(text: str) -> np.ndarray:
    """Кодирует подготовленную строку с ударениями '+' в массив токенов [2, ...ids..., 1]."""
    ids = [2]
    for ch in text.lower():
        tid = SYMBOL_TO_ID.get(ch)
        if tid is not None:
            ids.append(tid)
    ids.append(1)
    return np.array([ids], dtype=np.int64)


# ---------------------------------------------------------------------------
# Вспомогательные функции точного копирования слоёв из TorchScript-модулей
# ---------------------------------------------------------------------------

def _copy_linear(src: torch.jit.ScriptModule) -> nn.Linear:
    w = src.weight.detach().clone()
    has_bias = src.bias is not None
    layer = nn.Linear(w.shape[1], w.shape[0], bias=has_bias)
    with torch.no_grad():
        layer.weight.copy_(w)
        if has_bias:
            layer.bias.copy_(src.bias.detach().clone())
    return layer


def _copy_embedding(src: torch.jit.ScriptModule) -> nn.Embedding:
    w = src.weight.detach().clone()
    layer = nn.Embedding(w.shape[0], w.shape[1])
    with torch.no_grad():
        layer.weight.copy_(w)
    return layer


def _copy_conv1d(src: torch.jit.ScriptModule) -> nn.Conv1d:
    w = src.weight.detach().clone()
    has_bias = src.bias is not None
    k = src.kernel_size[0] if isinstance(src.kernel_size, (tuple, list)) else int(src.kernel_size)
    s = src.stride[0] if isinstance(src.stride, (tuple, list)) else int(src.stride)
    p = src.padding[0] if isinstance(src.padding, (tuple, list)) else int(src.padding)
    d = src.dilation[0] if isinstance(src.dilation, (tuple, list)) else int(src.dilation)
    g = int(src.groups)
    layer = nn.Conv1d(
        in_channels=w.shape[1] * g,
        out_channels=w.shape[0],
        kernel_size=k,
        stride=s,
        padding=p,
        dilation=d,
        groups=g,
        bias=has_bias,
    )
    with torch.no_grad():
        layer.weight.copy_(w)
        if has_bias:
            layer.bias.copy_(src.bias.detach().clone())
    return layer


def _copy_layernorm(src: torch.jit.ScriptModule) -> nn.LayerNorm:
    w = src.weight.detach().clone()
    layer = nn.LayerNorm(w.shape[0], eps=float(src.eps))
    with torch.no_grad():
        layer.weight.copy_(w)
        layer.bias.copy_(src.bias.detach().clone())
    return layer


# ---------------------------------------------------------------------------
# Чистые PyTorch-блоки, полностью эквивалентные архитектуре Silero v5
# ---------------------------------------------------------------------------

class CleanSelfAttention(nn.Module):
    """Упрощённый self-attention без fastpath-ветвлений `nn.MultiheadAttention`.

    Полностью совпадает с вызовом `self_attn(src, src, src, None, True, None, True, False)`
    в режиме `eval()` для `batch_first=True` и гарантирует чистый ONNX-граф без `prim::If`.
    """

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.embed_dim = int(src.embed_dim)
        self.num_heads = int(src.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        in_w = src.in_proj_weight.detach().clone()
        in_b = src.in_proj_bias.detach().clone()
        self.qkv = nn.Linear(self.embed_dim, self.embed_dim * 3, bias=True)
        with torch.no_grad():
            self.qkv.weight.copy_(in_w)
            self.qkv.bias.copy_(in_b)
        self.out_proj = _copy_linear(src.out_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, E)
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_weights, v)  # (B, H, L, D)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.out_proj(out)


class CleanPositionalEncoding(nn.Module):
    """Позиционное кодирование Silero с масштабируемым буфером `scale`."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.register_buffer("scale", src.scale.detach().clone())
        self.register_buffer("pe", src.pe.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (L, B, C)
        seq_len = x.shape[0]
        return x + self.scale * self.pe[:seq_len]


class CleanFFTBlock(nn.Module):
    """Блок FFT-трансформера (self-attention + свёрточный FFN), соответствующий Silero v5."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        if bool(src.use_linear) or bool(src.pitch_pred):
            raise ValueError("Обнаружены неожиданные флаги use_linear/pitch_pred в FFTBlock.")
        self.self_attn = CleanSelfAttention(src.self_attn)
        self.norm1 = _copy_layernorm(src.norm1)
        self.conv1 = _copy_conv1d(src.conv1)
        self.conv2 = _copy_conv1d(src.conv2)
        self.norm2 = _copy_layernorm(src.norm2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x)
        x = self.norm1(x + attn_out)
        xt = x.transpose(1, 2)
        ffn = self.conv2(F.relu(self.conv1(xt)))
        x = (xt + ffn).transpose(1, 2)
        return self.norm2(x)


class CleanForwardTransformer(nn.Module):
    """Прямой стек позиционного кодирования, 4 слоёв FFTBlock и финального LayerNorm."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.pos_encoder = CleanPositionalEncoding(src.pos_encoder)
        layers = []
        idx = 0
        while hasattr(src.layers, str(idx)):
            layers.append(CleanFFTBlock(getattr(src.layers, str(idx))))
            idx += 1
        self.layers = nn.ModuleList(layers)
        self.norm = _copy_layernorm(src.norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class CleanSeriesPredictor(nn.Module):
    """Общий предиктор длительности и высоты тона (`TransformerSeriesPredictor`)."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.embedding = _copy_embedding(src.embedding)
        self.speaker_embedding = _copy_embedding(src.speaker_embedding)
        self.transformer = CleanForwardTransformer(src.transformer)
        self.lin = _copy_linear(src.lin)

    def forward(self, tokens: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(tokens)  # (1, L, C)
        spk = self.speaker_embedding(speaker_ids).unsqueeze(1)  # (1, 1, C)
        x = emb + spk
        x = self.transformer(x)
        return self.lin(x)


class CleanMelEncoder(nn.Module):
    """Энкодер мел-спектрограммы (`OnnxMelEncoder`) при `articulation_emb=False`."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        if bool(src.articulation_emb):
            raise ValueError("Ожидался articulation_emb=False в OnnxMelEncoder.")
        self.embedding = _copy_embedding(src.embedding)
        self.speaker_embedding = _copy_embedding(src.speaker_embedding)
        self.encoder = CleanForwardTransformer(src.encoder)
        self.pitch_proj = _copy_conv1d(src.pitch_proj)
        self.pitch_strength = float(src.pitch_strength)

    def forward(
        self,
        tokens: torch.Tensor,
        speaker_ids: torch.Tensor,
        pitch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.embedding(tokens)
        spk = self.speaker_embedding(speaker_ids).unsqueeze(1)
        enc_out = self.encoder(emb + torch.zeros_like(emb)) + spk
        pitch_out = self.pitch_proj(pitch).transpose(1, 2) * self.pitch_strength
        return enc_out, pitch_out


class CleanHourGlassDecoder(nn.Module):
    """Декодер мел-спектрограммы (`OnnxMelDecoder` + `HourGlassTransformer`).

    Сохраняем точное поведение исходного TorchScript-графа:
    - выравнивание длины вправо до кратности `shorten_factor = 3`;
    - внутри `shorten_layers` используется второй слой (как в оригинальном `forward` Silero v5).
    """

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        dec = src.decoder
        self.shorten_factor = int(dec.shorten_factor)
        self.pos_encoder = CleanPositionalEncoding(dec.pos_encoder)
        self.pre_layer = CleanFFTBlock(getattr(dec.pre_vanilla_layers, "0"))

        pool = dec.downsample.avg_pool
        pk = pool.kernel_size[0] if isinstance(pool.kernel_size, (tuple, list)) else int(pool.kernel_size)
        ps = pool.stride[0] if isinstance(pool.stride, (tuple, list)) else int(pool.stride)
        pp = pool.padding[0] if isinstance(pool.padding, (tuple, list)) else int(pool.padding)
        self.avg_pool = nn.AvgPool1d(kernel_size=pk, stride=ps, padding=pp)

        # Оригинальный граф Silero перезаписывает результат shorten_layers[0] вызовом shorten_layers[1](downsampled).
        self.shorten_layer_1 = CleanFFTBlock(getattr(dec.shorten_layers, "1"))

        self.upsample_proj = _copy_linear(dec.upsample.proj)
        self.upsample_dim = int(dec.upsample.dim)

        self.post_layer = CleanFFTBlock(getattr(dec.post_vanilla_layers, "0"))
        self.norm = _copy_layernorm(dec.norm)
        self.lin = _copy_linear(src.lin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        orig_len = x.shape[1]
        x = self.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        x = self.pre_layer(x)

        sf = self.shorten_factor
        rem = orig_len % sf
        pad_right = (sf - rem) % sf
        x_pad = F.pad(x, (0, 0, 0, pad_right))
        x_res = x_pad

        down = self.avg_pool(x_pad.transpose(1, 2)).transpose(1, 2)
        down = self.shorten_layer_1(down)

        up = self.upsample_proj(down)
        up = up.view(up.shape[0], -1, self.upsample_dim)
        x = (up + x_res)[:, :orig_len, :]

        x = self.post_layer(x)
        x = self.norm(x)
        return self.lin(x).transpose(1, 2)


class CleanConvNeXtBlock(nn.Module):
    """Блок ConvNeXt вокодера `JitV4Backbone`."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.dwconv = _copy_conv1d(src.dwconv)
        self.norm = _copy_layernorm(src.norm)
        self.pwconv1 = _copy_linear(src.pwconv1)
        self.pwconv2 = _copy_linear(src.pwconv2)
        self.register_buffer("gamma", src.gamma.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        return residual + x.transpose(1, 2)


class CleanVocoder(nn.Module):
    """Вокодер `JitV4` (ConvNeXt backbone + STFT head)."""

    def __init__(self, src: torch.jit.ScriptModule) -> None:
        super().__init__()
        bb = src.backbone
        self.embed = _copy_conv1d(bb.embed)
        self.norm = _copy_layernorm(bb.norm)
        blocks = []
        idx = 0
        while hasattr(bb.convnext, str(idx)):
            blocks.append(CleanConvNeXtBlock(getattr(bb.convnext, str(idx))))
            idx += 1
        self.convnext = nn.ModuleList(blocks)
        self.final_layer_norm = _copy_layernorm(bb.final_layer_norm)
        self.head_out = _copy_linear(src.head.out)

    def forward(self, mel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embed(mel)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.convnext:
            x = blk(x)
        x = self.final_layer_norm(x.transpose(1, 2))
        spec_params = self.head_out(x).transpose(1, 2)
        mag, phase = torch.chunk(spec_params, 2, dim=1)
        mag = torch.clamp(torch.exp(mag), max=100.0)
        return mag, torch.cos(phase), torch.sin(phase)


class RealIstftConvTranspose(nn.Module):
    """Вещественная реализация iSTFT через `F.conv_transpose1d` для ONNX-совместимости."""

    def __init__(
        self,
        window: torch.Tensor,
        n_fft: int,
        hop_length: int,
        win_length: int,
        padding: str,
    ) -> None:
        super().__init__()
        if padding != "same":
            raise ValueError(f"Ожидался padding='same' в модуле istft, получено: {padding!r}")
        if n_fft != win_length:
            raise ValueError(
                f"Ожидалось совпадение n_fft ({n_fft}) и win_length ({win_length})."
            )

        self.hop_length = int(hop_length)
        self.pad = (int(win_length) - int(hop_length)) // 2
        n_bins = int(n_fft) // 2 + 1

        w = window.detach().to(torch.float32).cpu()
        n = torch.arange(n_fft, dtype=torch.float32).unsqueeze(0)
        k = torch.arange(n_bins, dtype=torch.float32).unsqueeze(1)
        angles = (2.0 * math.pi / n_fft) * (k * n)

        scale = torch.full((n_bins, 1), 2.0 / n_fft, dtype=torch.float32)
        scale[0, 0] = 1.0 / n_fft
        if n_fft % 2 == 0:
            scale[-1, 0] = 1.0 / n_fft

        w_row = w.unsqueeze(0)
        cos_basis = torch.cos(angles) * scale * w_row
        sin_basis = -torch.sin(angles) * scale * w_row

        # Храним матрицу базиса iSTFT в float32 при трассировке; после экспорта в ONNX
        # сжимаем именно этот буфер в float16 + Cast(fp16->fp32), чтобы constant folding не развернул его обратно.
        istft_weight = torch.cat([cos_basis, sin_basis], dim=0).unsqueeze(1)
        self.register_buffer("istft_weight", istft_weight)
        self.register_buffer("window_sq", (w * w).view(1, 1, win_length))

    def forward(self, mag: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor) -> torch.Tensor:
        spec_ri = torch.cat([mag * cos_p, mag * sin_p], dim=1)
        y = F.conv_transpose1d(spec_ri, self.istft_weight, stride=self.hop_length)
        ones = torch.ones_like(mag[:, :1, :])
        env = F.conv_transpose1d(ones, self.window_sq, stride=self.hop_length)
        if self.pad > 0:
            y = y[:, :, self.pad : -self.pad]
            env = env[:, :, self.pad : -self.pad]
        return (y / torch.clamp(env, min=1e-11)).squeeze(1)


class PureSileroV5(nn.Module):
    """Полностью чистая PyTorch-версия Silero TTS v5 для экспорта в один ONNX-файл."""

    def __init__(self, jit_model: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.dur_pred = CleanSeriesPredictor(jit_model.dur_predictor.dur_pred)
        self.pitch_pred = CleanSeriesPredictor(jit_model.pitch_predictor.pitch_pred)
        self.mel_encoder = CleanMelEncoder(jit_model.mel_encoder)
        self.mel_decoder = CleanHourGlassDecoder(jit_model.mel_decoder)
        self.vocoder = CleanVocoder(jit_model.vocoder)
        self.istft = RealIstftConvTranspose(
            window=jit_model.istft.window,
            n_fft=int(jit_model.istft.n_fft),
            hop_length=int(jit_model.istft.hop_length),
            win_length=int(jit_model.istft.win_length),
            padding=str(jit_model.istft.padding),
        )

    @staticmethod
    def _expand_by_durations(x: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        """Эквивалент `torch.repeat_interleave(x, durations, dim=0)` через `cumsum` и `index_select`."""
        cum_dur = torch.cumsum(durations, dim=0)  # (L,)
        total_frames = cum_dur[-1]
        frame_idx = torch.arange(total_frames, dtype=cum_dur.dtype, device=cum_dur.device)
        token_idx = torch.sum(
            (frame_idx.unsqueeze(1) >= cum_dur.unsqueeze(0)).to(torch.int64), dim=1
        )
        return torch.index_select(x, 0, token_idx)

    def forward(self, sequence: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
        """Синтезирует моно-аудио 48 кГц для батча размером 1.

        Входы:
            sequence: int64 (1, seq_len), токены [2, ...ids..., 1].
            speaker_ids: int64 (1,), индекс диктора.
        Выход:
            audio: float32 (1, audio_len).
        """
        log_dur = self.dur_pred(sequence, speaker_ids).squeeze(-1)  # (1, L)
        dur = torch.round(torch.exp(log_dur) - 1.0).squeeze(0).to(torch.int64)
        dur_first = torch.clamp(dur[:1], max=5)
        dur_clamped = torch.cat([dur_first, dur[1:]], dim=0)

        pitch = self.pitch_pred(sequence, speaker_ids).transpose(1, 2)  # (1, 1, L)
        mel_enc, pitch_proj = self.mel_encoder(sequence, speaker_ids, pitch)

        dur_pos = torch.clamp(dur_clamped, min=0)
        combined = mel_enc.squeeze(0) + pitch_proj.squeeze(0)
        expanded = self._expand_by_durations(combined, dur_pos).unsqueeze(0)

        mel = self.mel_decoder(expanded)
        mag, cos_p, sin_p = self.vocoder(mel)
        return self.istft(mag, cos_p, sin_p)


# ---------------------------------------------------------------------------
# Проверки и экспорт
# ---------------------------------------------------------------------------

def verify_pure_vs_jit(jit_model: torch.jit.ScriptModule, pure_model: PureSileroV5) -> None:
    """Проверяет точность чистой PyTorch-копии относительно исходного .jit."""
    seq = torch.from_numpy(encode_text(TEST_PHRASES[1]))
    spk = torch.tensor([TEST_SPEAKERS[0][1]], dtype=torch.int64)
    with torch.no_grad():
        ref = jit_model(seq, spk).squeeze().cpu().numpy()
        got = pure_model(seq, spk).squeeze().cpu().numpy()
    if ref.shape != got.shape:
        raise RuntimeError(f"Несовпадение длины Pure vs JIT: {got.shape} != {ref.shape}")
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    max_abs = float(np.max(np.abs(ref - got)))
    print(f"[PURE vs JIT] shape={ref.shape}, cos={cos:.8f}, max_abs={max_abs:.6e}")
    if cos < 0.9999 or max_abs > 1e-3:
        raise RuntimeError(f"Чистая модель расходится с JIT: cos={cos}, max_abs={max_abs}")


def export_onnx(pure_model: PureSileroV5, output_path: Path, opset: int = 17) -> None:
    """Трассирует чистую PyTorch-модель и экспортирует её в ONNX с динамическими осями."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_seq = torch.from_numpy(encode_text(TEST_PHRASES[2]))
    dummy_spk = torch.tensor([TEST_SPEAKERS[0][1]], dtype=torch.int64)

    print(f"Экспорт в ONNX (opset={opset}) -> {output_path} ...")
    t0 = time.perf_counter()
    with torch.no_grad():
        export_kwargs = dict(
            input_names=["sequence", "speaker_ids"],
            output_names=["audio"],
            dynamic_axes={
                "sequence": {1: "seq_len"},
                "audio": {1: "audio_len"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(
                pure_model,
                (dummy_seq, dummy_spk),
                str(output_path),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                pure_model,
                (dummy_seq, dummy_spk),
                str(output_path),
                **export_kwargs,
            )
    elapsed = time.perf_counter() - t0
    raw_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Экспорт завершён за {elapsed:.2f} с, исходный размер: {raw_size_mb:.2f} МБ")

    print("Сжатие базиса istft.istft_weight в float16 (+ Cast->float32 при загрузке в ORT)...")
    model_proto = onnx.load(str(output_path))
    _compress_initializer_fp16(model_proto, "istft.istft_weight")
    onnx.save(model_proto, str(output_path))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Размер после сжатия базиса iSTFT: {size_mb:.2f} МБ (экономия {raw_size_mb - size_mb:.2f} МБ)")

    print("Проверка целостности ONNX-графа (onnx.checker.check_model) ...")
    onnx.checker.check_model(str(output_path))
    print("ONNX checker: OK")


def _compress_initializer_fp16(model_proto: onnx.ModelProto, target_name: str) -> None:
    """Переводит заданный float32-инициализатор в float16 и вставляет Cast в float32 перед потребителями."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model_proto.graph
    target_idx = None
    for idx, init in enumerate(graph.initializer):
        if init.name == target_name:
            target_idx = idx
            break
    if target_idx is None:
        raise RuntimeError(f"Не найден инициализатор {target_name!r} для сжатия в float16.")

    arr_fp32 = numpy_helper.to_array(graph.initializer[target_idx])
    fp16_name = f"{target_name}_fp16"
    fp16_init = numpy_helper.from_array(arr_fp32.astype(np.float16), name=fp16_name)
    graph.initializer.pop(target_idx)
    graph.initializer.insert(target_idx, fp16_init)

    cast_node = helper.make_node(
        "Cast",
        inputs=[fp16_name],
        outputs=[target_name],
        name=f"Cast_{target_name}_fp16_to_fp32",
        to=TensorProto.FLOAT,
    )
    # Вставляем Cast непосредственно перед первым узлом-потребителем.
    insert_pos = 0
    for node_idx, node in enumerate(graph.node):
        if target_name in node.input:
            insert_pos = node_idx
            break
    graph.node.insert(insert_pos, cast_node)


def verify_onnx_vs_jit(jit_model: torch.jit.ScriptModule, onnx_path: Path) -> None:
    """Сравнивает ONNX Runtime (CPU) с оригинальной PyTorch JIT-моделью по фразам и дикторам."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    warm_seq = encode_text(TEST_PHRASES[0])
    warm_spk = np.array([TEST_SPEAKERS[0][1]], dtype=np.int64)
    with torch.no_grad():
        _ = jit_model(torch.from_numpy(warm_seq), torch.from_numpy(warm_spk))
    _ = session.run(["audio"], {"sequence": warm_seq, "speaker_ids": warm_spk})

    jit_total = 0.0
    ort_total = 0.0
    audio_total = 0.0
    min_cos = 1.0
    max_diff_all = 0.0
    failures: List[str] = []

    print("\n=== Проверка эквивалентности ONNX vs JIT (CPU) ===")
    for idx, phrase in enumerate(TEST_PHRASES):
        spk_name, spk_id = TEST_SPEAKERS[idx % len(TEST_SPEAKERS)]
        seq_np = encode_text(phrase)
        spk_np = np.array([spk_id], dtype=np.int64)

        t0 = time.perf_counter()
        with torch.no_grad():
            ref = jit_model(torch.from_numpy(seq_np), torch.from_numpy(spk_np)).squeeze().cpu().numpy()
        t_jit = time.perf_counter() - t0

        t0 = time.perf_counter()
        got = session.run(["audio"], {"sequence": seq_np, "speaker_ids": spk_np})[0].squeeze()
        t_ort = time.perf_counter() - t0

        dur_s = ref.shape[0] / 48000.0
        jit_total += t_jit
        ort_total += t_ort
        audio_total += dur_s

        if ref.shape != got.shape:
            failures.append(f"фраза #{idx} ({spk_name}): длина {got.shape} != {ref.shape}")
            print(f"  [FAIL] #{idx} {spk_name}: длина {got.shape} != {ref.shape}")
            continue

        cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
        max_abs = float(np.max(np.abs(ref - got)))
        min_cos = min(min_cos, cos)
        max_diff_all = max(max_diff_all, max_abs)
        ok = cos >= 0.999 and max_abs < 5e-3
        if not ok:
            failures.append(f"фраза #{idx} ({spk_name}): cos={cos:.6f}, max_abs={max_abs:.6e}")
        print(
            f"  [{'OK' if ok else 'FAIL'}] #{idx} {spk_name:12s} | len={dur_s:.2f}s | "
            f"cos={cos:.8f} | max_abs={max_abs:.6e} | JIT={t_jit*1000:.1f}мс ORT={t_ort*1000:.1f}мс"
        )

    ctrl_seq = encode_text(TEST_PHRASES[1])
    for spk_name, spk_id in TEST_SPEAKERS:
        spk_np = np.array([spk_id], dtype=np.int64)
        with torch.no_grad():
            ref = jit_model(torch.from_numpy(ctrl_seq), torch.from_numpy(spk_np)).squeeze().cpu().numpy()
        got = session.run(["audio"], {"sequence": ctrl_seq, "speaker_ids": spk_np})[0].squeeze()
        if ref.shape != got.shape:
            failures.append(f"диктор {spk_name}: длина {got.shape} != {ref.shape}")
            continue
        cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
        max_abs = float(np.max(np.abs(ref - got)))
        min_cos = min(min_cos, cos)
        max_diff_all = max(max_diff_all, max_abs)
        ok = cos >= 0.999 and max_abs < 5e-3
        if not ok:
            failures.append(f"диктор {spk_name}: cos={cos:.6f}, max_abs={max_abs:.6e}")
        print(f"  [{'OK' if ok else 'FAIL'}] ctrl {spk_name:12s} | cos={cos:.8f} | max_abs={max_abs:.6e}")

    jit_rtf = jit_total / max(audio_total, 1e-6)
    ort_rtf = ort_total / max(audio_total, 1e-6)
    print(
        f"\nИтог: min_cos={min_cos:.8f}, max_abs={max_diff_all:.6e}, "
        f"JIT RTF={jit_rtf:.4f}, ORT RTF={ort_rtf:.4f} (отношение ORT/JIT={ort_rtf/max(jit_rtf,1e-6):.2f}x)"
    )

    if failures:
        raise RuntimeError("Проверка эквивалентности провалена:\n  - " + "\n  - ".join(failures))


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_jit = repo_root / "frontend/android/app/src/main/assets/models/v5_cis_base_nostress.jit"
    default_onnx = repo_root / "frontend/android/app/src/main/assets/models/v5_cis_base_nostress.onnx"

    parser = argparse.ArgumentParser(description="Экспорт Silero v5 JIT в ONNX.")
    parser.add_argument("--jit", type=Path, default=default_jit, help="Путь к исходному .jit файлу")
    parser.add_argument("--out", type=Path, default=default_onnx, help="Путь к выходному .onnx файлу")
    parser.add_argument("--opset", type=int, default=17, help="Версия ONNX opset")
    args = parser.parse_args()

    if not args.jit.exists():
        print(f"ОШИБКА: не найден исходный файл модели: {args.jit}", file=sys.stderr)
        return 1

    print(f"Загрузка TorchScript-модели: {args.jit}")
    jit_model = torch.jit.load(str(args.jit), map_location="cpu")
    jit_model.eval()

    print("Сборка чистой PyTorch-модели PureSileroV5...")
    pure_model = PureSileroV5(jit_model)
    pure_model.eval()

    verify_pure_vs_jit(jit_model, pure_model)
    export_onnx(pure_model, args.out, opset=args.opset)
    verify_onnx_vs_jit(jit_model, args.out)
    print("\nУСПЕШНО: ONNX-модель готова и прошла все проверки эквивалентности.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
