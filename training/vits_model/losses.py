"""Функции потерь для обучения VITS (LSGAN + Feature Matching + KL-дивергенция)."""

from __future__ import annotations

import torch


def feature_loss(fmap_r: list[list[torch.Tensor]], fmap_g: list[list[torch.Tensor]]) -> torch.Tensor:
    """Feature Matching loss по промежуточным картам признаков дискриминатора."""
    loss = torch.zeros(1, device=fmap_r[0][0].device, dtype=fmap_r[0][0].dtype)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl = rl.float().detach()
            gl = gl.float()
            loss = loss + torch.mean(torch.abs(rl - gl))
    return loss * 2.0


def discriminator_loss(
    disc_real_outputs: list[torch.Tensor],
    disc_generated_outputs: list[torch.Tensor],
) -> tuple[torch.Tensor, list[float], list[float]]:
    """LSGAN-потери дискриминатора (реальные -> 1, сгенерированные -> 0)."""
    loss = torch.zeros(1, device=disc_real_outputs[0].device, dtype=torch.float32)
    r_losses: list[float] = []
    g_losses: list[float] = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1.0 - dr) ** 2)
        g_loss = torch.mean(dg ** 2)
        loss = loss + (r_loss + g_loss)
        r_losses.append(float(r_loss.item()))
        g_losses.append(float(g_loss.item()))
    return loss, r_losses, g_losses


def generator_loss(disc_outputs: list[torch.Tensor]) -> tuple[torch.Tensor, list[float]]:
    """LSGAN-потери генератора (обман дискриминатора -> 1)."""
    loss = torch.zeros(1, device=disc_outputs[0].device, dtype=torch.float32)
    gen_losses: list[float] = []
    for dg in disc_outputs:
        dg = dg.float()
        l = torch.mean((1.0 - dg) ** 2)
        gen_losses.append(float(l.item()))
        loss = loss + l
    return loss, gen_losses


def kl_loss(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    """KL-дивергенция между апостериорным распределением аудио и априорным распределением текста."""
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl = kl + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * torch.clamp(logs_p, min=-10.0, max=10.0))
    kl = torch.sum(kl * z_mask)
    return kl / torch.clamp(torch.sum(z_mask), min=1.0)
