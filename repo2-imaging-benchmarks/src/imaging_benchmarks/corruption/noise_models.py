from __future__ import annotations

import numpy as np

from ..utils_rng import rng_from_seed


def gaussian_noise(x: np.ndarray, *, sigma: float, seed: int) -> np.ndarray:
    rng = rng_from_seed(seed)
    y = x.astype(np.float32) + rng.normal(0.0, float(sigma), size=x.shape).astype(np.float32)
    return np.clip(y, 0, 1)


def poisson_gaussian_noise(x: np.ndarray, *, peak: float, sigma: float, seed: int) -> np.ndarray:
    """Poisson-Gaussian noise model common in fluorescence microscopy."""
    rng = rng_from_seed(seed)
    peak = float(peak)
    sigma = float(sigma)

    scaled = np.clip(x, 0, 1) * peak
    pois = rng.poisson(scaled).astype(np.float32) / max(peak, 1e-6)
    y = pois + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(y, 0, 1)
