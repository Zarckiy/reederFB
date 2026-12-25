"""Вспомогательные тензорные утилиты для VITS (MIT)."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch.nn import functional as F


def init_weights(m: torch.nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    """Инициализирует свёрточные слои нормальным распределением."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    """Вычисляет симметричный padding для одномерной свёртки."""
    return int((kernel_size * dilation - dilation) / 2)


def convert_pad_shape(pad_shape: list[list[int]]) -> list[int]:
    """Преобразует вложенный список padding в плоский формат torch.nn.functional.pad."""
    l = pad_shape[::-1]
    return [item for sublist in l for item in sublist]


def intersperse(lst: list[int], item: int) -> list[int]:
    """Вставляет разделитель item между всеми элементами списка."""
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = lst
    return result


def sequence_mask(length: torch.Tensor, max_length: Optional[int | torch.Tensor] = None) -> torch.Tensor:
    """Строит булеву маску валидных позиций [B, max_length] (динамически совместима с ONNX)."""
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Преобразует целочисленные длительности фонем [B, 1, T_x] в матрицу выравнивания [B, 1, T_y, T_x]."""
    b, _, t_y, t_x = mask.shape
    cum_duration = torch.cumsum(duration, -1)
    cum_duration_flat = cum_duration.view(b * t_x)
    path = sequence_mask(cum_duration_flat, t_y).to(mask.dtype)
    path = path.view(b, t_x, t_y)
    path = path - F.pad(path, convert_pad_shape([[0, 0], [1, 0], [0, 0]]))[:, :-1]
    path = path.unsqueeze(1).transpose(2, 3) * mask
    return path


def slice_segments(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 4) -> torch.Tensor:
    """Вырезает случайные обучающие окна длины segment_size из тензора [B, C, T]."""
    ret = torch.zeros_like(x[:, :, :segment_size])
    for i in range(x.size(0)):
        idx_str = int(ids_str[i].item())
        idx_end = idx_str + segment_size
        ret[i] = x[i, :, idx_str:idx_end]
    return ret


def rand_slice_segments(x: torch.Tensor, x_lengths: Optional[torch.Tensor] = None, segment_size: int = 4):
    """Выбирает случайные стартовые индексы и вырезает окна длины segment_size."""
    b, d, t = x.size()
    if x_lengths is None:
        x_lengths = torch.full((b,), t, dtype=torch.long, device=x.device)
    ids_str_max = torch.clamp(x_lengths - segment_size + 1, min=1)
    ids_str = (torch.rand([b], device=x.device) * ids_str_max).to(dtype=torch.long)
    ret = slice_segments(x, ids_str, segment_size)
    return ret, ids_str


@torch.jit.script
def fused_add_tanh_sigmoid_multiply(input_a: torch.Tensor, input_b: torch.Tensor, n_channels: torch.Tensor) -> torch.Tensor:
    """Вентильная активация WaveNet: tanh(x1) * sigmoid(x2)."""
    n_channels_int = int(n_channels[0])
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    return t_act * s_act


def clip_grad_value_(parameters, clip_value: Optional[float], norm_type: float = 2.0) -> float:
    """Ограничивает градиенты по значению и возвращает суммарную L2-норму градиента."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if clip_value is not None:
        clip_value = float(clip_value)
    total_norm = 0.0
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += float(param_norm.item()) ** norm_type
        if clip_value is not None:
            p.grad.data.clamp_(min=-clip_value, max=clip_value)
    return total_norm ** (1.0 / norm_type)
