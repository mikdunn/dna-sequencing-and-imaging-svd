from __future__ import annotations

import numpy as np


def svd_spectrum(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (singular_values, cumulative_energy).

    Energy is computed from squared singular values.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("Expected a 2D matrix")

    _, s, _ = np.linalg.svd(X, full_matrices=False)
    ss = np.square(s.astype(np.float64, copy=False))
    denom = float(np.sum(ss))
    energy = np.cumsum(ss) / (denom if denom > 0 else 1.0)
    return s, energy


def low_rank_approx(X: np.ndarray, *, rank: int) -> np.ndarray:
    """Best rank-r approximation by SVD (Frobenius-optimal)."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("Expected a 2D matrix")

    r = int(rank)
    if r < 1:
        raise ValueError("rank must be >= 1")

    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = min(r, len(s))
    return (U[:, :r] @ np.diag(s[:r]) @ Vt[:r, :]).astype(np.float32)
