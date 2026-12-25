"""Вычисление линейных и мел-спектрограмм для обучения VITS (поддержка 22050 / 44100 / 48000 Гц)."""

from __future__ import annotations

from typing import Optional

import librosa
import torch
from torch.nn import functional as F

_MEL_BASIS: dict[str, torch.Tensor] = {}
_HANN_WINDOW: dict[str, torch.Tensor] = {}


def dynamic_range_compression_torch(x: torch.Tensor, c: float = 1.0, clip_val: float = 1e-5) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=clip_val) * c)


def spectrogram_torch(
    y: torch.Tensor,
    n_fft: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    center: bool = False,
) -> torch.Tensor:
    """Вычисляет амплитудный спектр STFT [B, n_fft//2 + 1, T] из аудиосигнала [B, samples]."""
    dtype_device = f"{y.dtype}_{y.device}"
    wnsize_dtype_device = f"{win_size}_{dtype_device}"
    if wnsize_dtype_device not in _HANN_WINDOW:
        _HANN_WINDOW[wnsize_dtype_device] = torch.hann_window(win_size).to(dtype=y.dtype, device=y.device)

    pad_len = int((n_fft - hop_size) / 2)
    y = F.pad(y.unsqueeze(1), (pad_len, pad_len), mode="reflect").squeeze(1)

    spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=_HANN_WINDOW[wnsize_dtype_device],
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-6)
    return spec


def spec_to_mel_torch(
    spec: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    fmin: float,
    fmax: Optional[float],
) -> torch.Tensor:
    """Преобразует линейную спектрограмму в лог-мел-спектрограмму."""
    dtype_device = f"{spec.dtype}_{spec.device}"
    key = f"{sampling_rate}_{n_fft}_{num_mels}_{fmin}_{fmax}_{dtype_device}"
    if key not in _MEL_BASIS:
        mel = librosa.filters.mel(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)
        _MEL_BASIS[key] = torch.from_numpy(mel).to(dtype=spec.dtype, device=spec.device)
    mel_spec = torch.matmul(_MEL_BASIS[key], spec)
    return dynamic_range_compression_torch(mel_spec)


def mel_spectrogram_torch(
    y: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    fmin: float,
    fmax: Optional[float],
    center: bool = False,
) -> torch.Tensor:
    """Вычисляет лог-мел-спектрограмму напрямую из аудиосигнала [B, samples]."""
    spec = spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center=center)
    return spec_to_mel_torch(spec, n_fft, num_mels, sampling_rate, fmin, fmax)
