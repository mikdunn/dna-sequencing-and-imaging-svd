from __future__ import annotations

import numpy as np


def _choose_rank_from_energy(s: np.ndarray, energy: float) -> int:
    if not (0.0 < energy <= 1.0):
        raise ValueError("energy must be in (0, 1]")
    ss = np.square(s)
    cum = np.cumsum(ss) / np.sum(ss)
    return int(np.searchsorted(cum, float(energy), side="left") + 1)


def svd_image(
    img: np.ndarray,
    rank: int | None = None,
    *,
    energy: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute a low-rank SVD approximation.

    Exactly one of `rank` or `energy` must be provided.
    Returns (reconstruction, diagnostics).

    Input is expected to be 2D (H,W) float in [0,1].
    """
    if (rank is None) == (energy is None):
        raise ValueError("Provide exactly one of rank or energy")

    x = np.asarray(img)
    if x.ndim != 2:
        raise ValueError("Expected a single-channel 2D image")
    x = x.astype(np.float32, copy=False)

    # SVD
    U, s, Vt = np.linalg.svd(x, full_matrices=False)

    r = int(rank) if rank is not None else _choose_rank_from_energy(s, float(energy))
    r = max(1, min(r, len(s)))

    xr = (U[:, :r] @ np.diag(s[:r]) @ Vt[:r, :]).astype(np.float32)
    xr = np.clip(xr, 0, 1)

    ss = np.square(s)
    energy_curve = np.cumsum(ss) / np.sum(ss)
    diag = {
        "rank": r,
        "singular_values": s,
        "energy_curve": energy_curve,
        "energy_at_rank": float(energy_curve[r - 1]),
    }
    return xr, diag
