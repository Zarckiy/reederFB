"""Быстрый Monotonic Alignment Search (MAS) на базе Numba JIT (BSD-2-Clause, без Cython под Windows)."""

from __future__ import annotations

import numpy as np
import torch

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn
        return _wrap


@njit(cache=True)
def _maximum_path_each_nb(path: np.ndarray, value: np.ndarray, t_y: int, t_x: int, max_neg_val: float = -1e9) -> None:
    """Находит оптимальный монотонный путь выравнивания для одного примера в батче."""
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[y - 1, x]
            if x == 0:
                if y == 0:
                    v_prev = 0.0
                else:
                    v_prev = max_neg_val
            else:
                v_prev = value[y - 1, x - 1]
            value[y, x] += max(v_prev, v_cur)

    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index = index - 1


@njit(cache=True)
def _maximum_path_batch_nb(paths: np.ndarray, values: np.ndarray, t_ys: np.ndarray, t_xs: np.ndarray) -> None:
    b = paths.shape[0]
    for i in range(b):
        _maximum_path_each_nb(paths[i], values[i], int(t_ys[i]), int(t_xs[i]))


def maximum_path(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Вычисляет матрицу выравнивания [B, T_y, T_x] по матрице лог-вероятностей neg_cent [B, T_y, T_x]."""
    device = neg_cent.device
    dtype = neg_cent.dtype
    vals = np.ascontiguousarray(neg_cent.detach().cpu().numpy().astype(np.float32))
    paths = np.zeros(vals.shape, dtype=np.int32)

    # mask имеет форму [B, T_y, T_x]: sum(1) даёт T_y (кадры спектрограммы), sum(2) даёт T_x (фонемы).
    t_y_max = mask.sum(1)[:, 0].detach().cpu().numpy().astype(np.int32)
    t_x_max = mask.sum(2)[:, 0].detach().cpu().numpy().astype(np.int32)

    _maximum_path_batch_nb(paths, vals, t_y_max, t_x_max)
    return torch.from_numpy(paths).to(device=device, dtype=dtype)
