from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr(x_true: np.ndarray, x_pred: np.ndarray, *, data_range: float = 1.0) -> float:
    x_true = x_true.astype(np.float64)
    x_pred = x_pred.astype(np.float64)
    mse = np.mean((x_true - x_pred) ** 2)
    if mse <= 0:
        return float("inf")
    return float(20 * np.log10(data_range) - 10 * np.log10(mse))


def ssim(x_true: np.ndarray, x_pred: np.ndarray, *, data_range: float = 1.0) -> float:
    return float(structural_similarity(x_true, x_pred, data_range=data_range))
