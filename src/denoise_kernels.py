"""Classical denoising kernels used by the benchmark harness.

This module is intentionally CPU-first and NumPy/SciPy/scikit-image only.
It is a stepping stone for the future standalone "Repo 1" denoising-kernels project.

Kernels implemented here are the M1 baselines:
- Global SVD (existing imagesvd)
- Patch-stack POD/PCA denoising
- Hankel-SVD (scanline trajectory embedding)
- Nonlocal low-rank (group similar patches + SVD shrinkage)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .imagesvd import svd_image


@dataclass(frozen=True)
class PatchParams:
    patch_size: int = 8
    stride: int = 4


def _ensure_float2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("Expected a single-channel 2D image")
    x = x.astype(np.float32, copy=False)
    x = np.clip(x, 0, 1)
    return x


def _grid_starts(n: int, *, patch_size: int, stride: int) -> list[int]:
    if n < patch_size:
        return [0]
    starts = list(range(0, n - patch_size + 1, stride))
    if starts[-1] != (n - patch_size):
        starts.append(n - patch_size)
    return starts


def _extract_patches(x: np.ndarray, params: PatchParams) -> tuple[np.ndarray, tuple[list[int], list[int]]]:
    """Extract overlapping patches with guaranteed border coverage.

    Returns (patches, (y_starts, x_starts)) where patches is (N, P, P).
    """
    P = int(params.patch_size)
    S = int(params.stride)
    if P <= 1 or S <= 0:
        raise ValueError("patch_size must be >1 and stride must be >0")

    H, W = x.shape
    y_starts = _grid_starts(H, patch_size=P, stride=S)
    x_starts = _grid_starts(W, patch_size=P, stride=S)

    patches = []
    for y0 in y_starts:
        for x0 in x_starts:
            patches.append(x[y0 : y0 + P, x0 : x0 + P])

    return np.stack(patches, axis=0).astype(np.float32), (y_starts, x_starts)


def _aggregate_patches(
    patches: np.ndarray,
    grid: tuple[list[int], list[int]],
    image_shape: tuple[int, int],
    params: PatchParams,
) -> np.ndarray:
    P = int(params.patch_size)
    y_starts, x_starts = grid
    H, W = image_shape

    out = np.zeros((H, W), dtype=np.float32)
    wgt = np.zeros((H, W), dtype=np.float32)

    idx = 0
    for y0 in y_starts:
        for x0 in x_starts:
            out[y0 : y0 + P, x0 : x0 + P] += patches[idx]
            wgt[y0 : y0 + P, x0 : x0 + P] += 1.0
            idx += 1

    out = out / np.maximum(wgt, 1e-8)
    return np.clip(out, 0, 1)


def global_svd(x: np.ndarray, *, rank: int | None = None, energy: float | None = None) -> tuple[np.ndarray, dict]:
    x = _ensure_float2d(x)
    y, diag = svd_image(x, rank=rank, energy=energy)
    diag = {**diag, "kernel": "global_svd"}
    return y.astype(np.float32), diag


def patch_pod(
    x: np.ndarray,
    *,
    patch_size: int = 8,
    stride: int = 4,
    rank: int | None = 20,
    energy: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Patch-stack POD/PCA denoising.

    Build Y in R^(d x N) where each column is a vectorized patch.
    Then SVD and project patches onto leading left-singular subspace.

    Exactly one of rank/energy must be provided.
    """
    x = _ensure_float2d(x)
    params = PatchParams(patch_size=int(patch_size), stride=int(stride))

    patches, grid = _extract_patches(x, params)
    N = patches.shape[0]
    d = patches.shape[1] * patches.shape[2]

    Y = patches.reshape(N, d).T  # (d, N)
    # Center columns (remove mean patch)
    mu = np.mean(Y, axis=1, keepdims=True)
    Yc = Y - mu

    U, s, Vt = np.linalg.svd(Yc, full_matrices=False)

    if (rank is None) == (energy is None):
        raise ValueError("Provide exactly one of rank or energy")

    if energy is not None:
        ss = np.square(s)
        cum = np.cumsum(ss) / np.sum(ss)
        r = int(np.searchsorted(cum, float(energy), side="left") + 1)
    else:
        r = int(rank)

    r = max(1, min(r, len(s)))

    Ur = U[:, :r]
    # Projection: Ur Ur^T Yc
    Yhat = (Ur @ (Ur.T @ Yc)) + mu
    patches_hat = Yhat.T.reshape(N, params.patch_size, params.patch_size)

    y = _aggregate_patches(patches_hat, grid, x.shape, params)

    ss = np.square(s)
    energy_curve = np.cumsum(ss) / np.sum(ss)
    diag = {
        "kernel": "patch_pod",
        "patch_size": params.patch_size,
        "stride": params.stride,
        "rank": r,
        "singular_values": s,
        "energy_curve": energy_curve,
        "energy_at_rank": float(energy_curve[r - 1]),
    }
    return y.astype(np.float32), diag


def hankel_scanline_svd(
    x: np.ndarray,
    *,
    window: int = 40,
    rank: int | None = 10,
    energy: float | None = None,
    blend: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Hankel-SVD denoising over scanlines.

    For each row and column:
    - form a 1D trajectory (Hankel) matrix using a sliding window
    - apply rank truncation / energy-based truncation
    - reconstruct the 1D signal by anti-diagonal averaging

    `blend` controls row/col fusion: y = blend*rows + (1-blend)*cols
    """
    x = _ensure_float2d(x)
    if (rank is None) == (energy is None):
        raise ValueError("Provide exactly one of rank or energy")

    w = int(window)
    if w < 4:
        raise ValueError("window must be >= 4")

    def _hankel_1d(sig: np.ndarray) -> np.ndarray:
        n = sig.shape[0]
        if w >= n:
            ww = max(4, n // 2)
        else:
            ww = w
        L = ww
        K = n - L + 1
        # H shape (L, K)
        return np.stack([sig[i : i + K] for i in range(L)], axis=0)

    def _inv_hankel(H: np.ndarray, n: int) -> np.ndarray:
        L, K = H.shape
        # Anti-diagonal averaging
        out = np.zeros(n, dtype=np.float32)
        cnt = np.zeros(n, dtype=np.float32)
        for i in range(L):
            for j in range(K):
                out[i + j] += H[i, j]
                cnt[i + j] += 1.0
        return out / np.maximum(cnt, 1e-8)

    def _denoise_1d(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = sig.shape[0]
        H = _hankel_1d(sig)
        U, s, Vt = np.linalg.svd(H, full_matrices=False)
        if energy is not None:
            ss = np.square(s)
            cum = np.cumsum(ss) / np.sum(ss)
            r = int(np.searchsorted(cum, float(energy), side="left") + 1)
        else:
            r = int(rank)
        r = max(1, min(r, len(s)))
        Hr = (U[:, :r] @ np.diag(s[:r]) @ Vt[:r, :]).astype(np.float32)
        rec = _inv_hankel(Hr, n)
        return rec, s

    # Rows
    rows = np.zeros_like(x, dtype=np.float32)
    s_row_all = []
    for i in range(x.shape[0]):
        rec, s = _denoise_1d(x[i, :])
        rows[i, :] = rec
        s_row_all.append(s)

    # Cols
    cols = np.zeros_like(x, dtype=np.float32)
    s_col_all = []
    for j in range(x.shape[1]):
        rec, s = _denoise_1d(x[:, j])
        cols[:, j] = rec
        s_col_all.append(s)

    b = float(blend)
    y = np.clip(b * rows + (1.0 - b) * cols, 0, 1)

    diag = {
        "kernel": "hankel_scanline_svd",
        "window": w,
        "rank": int(rank) if rank is not None else None,
        "energy": float(energy) if energy is not None else None,
        "blend": b,
        # Provide representative spectra: first row/col
        "singular_values_row0": np.asarray(s_row_all[0]),
        "singular_values_col0": np.asarray(s_col_all[0]),
    }
    return y.astype(np.float32), diag


def nonlocal_lowrank_svd(
    x: np.ndarray,
    *,
    patch_size: int = 8,
    stride: int = 4,
    group_size: int = 16,
    search_radius: int = 3,
    rank: int = 4,
) -> tuple[np.ndarray, dict]:
    """Nonlocal low-rank denoising using local search + SVD shrinkage.

    Implementation is intentionally simple (CPU) and meant as a baseline:
    - extract patches on a stride grid
    - for each reference patch, search within a (2R+1)x(2R+1) window of patch-grid neighbors
    - stack the most similar patches (by L2 distance) into Y (d x K)
    - low-rank reconstruct via SVD truncation
    - aggregate reconstructed patches back

    Notes:
    - This does not implement weighted nuclear norm shrinkage yet; M1 uses hard truncation.
    """
    x = _ensure_float2d(x)
    params = PatchParams(patch_size=int(patch_size), stride=int(stride))

    patches, grid = _extract_patches(x, params)  # (N, P, P)
    y_starts, x_starts = grid
    gh, gw = len(y_starts), len(x_starts)
    N = patches.shape[0]
    d = params.patch_size * params.patch_size
    Pvec = patches.reshape(N, d).astype(np.float32)

    K = int(group_size)
    R = int(search_radius)
    r = int(rank)
    K = max(2, min(K, (2 * R + 1) ** 2))

    recon = np.zeros_like(patches, dtype=np.float32)

    def _idx(ii: int, jj: int) -> int:
        return ii * gw + jj

    for ii in range(gh):
        for jj in range(gw):
            ref = _idx(ii, jj)
            # Candidate indices in local grid window
            i0 = max(0, ii - R)
            i1 = min(gh - 1, ii + R)
            j0 = max(0, jj - R)
            j1 = min(gw - 1, jj + R)
            cand = []
            for a in range(i0, i1 + 1):
                for b in range(j0, j1 + 1):
                    cand.append(_idx(a, b))

            cand = np.asarray(cand, dtype=int)
            dif = Pvec[cand] - Pvec[ref]
            dist = np.sum(dif * dif, axis=1)
            order = np.argsort(dist)
            sel = cand[order[:K]]

            Y = Pvec[sel].T  # (d, K)
            mu = np.mean(Y, axis=1, keepdims=True)
            Yc = Y - mu
            U, s, Vt = np.linalg.svd(Yc, full_matrices=False)
            rr = max(1, min(r, len(s)))
            Yhat = (U[:, :rr] @ np.diag(s[:rr]) @ Vt[:rr, :]) + mu

            # Reconstructed reference patch = column where sel==ref (or first)
            try:
                ref_pos = int(np.where(sel == ref)[0][0])
            except Exception:
                ref_pos = 0
            recon[ref] = Yhat[:, ref_pos].reshape(params.patch_size, params.patch_size)

    y = _aggregate_patches(recon, grid, x.shape, params)
    diag = {
        "kernel": "nonlocal_lowrank_svd",
        "patch_size": params.patch_size,
        "stride": params.stride,
        "group_size": K,
        "search_radius": R,
        "rank": r,
    }
    return y.astype(np.float32), diag
