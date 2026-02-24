from __future__ import annotations

from typing import Callable

import numpy as np

from ..types import DenoiseResult


def _identity(x: np.ndarray, **kwargs) -> DenoiseResult:
    return DenoiseResult(denoised=x.astype(np.float32), diagnostics={"method": "identity"})


def _svd_global(x: np.ndarray, **kwargs) -> DenoiseResult:
    from ...imagesvd import svd_image

    rank = kwargs.get("rank")
    energy = kwargs.get("energy")
    out, diag = svd_image(x, rank=rank, energy=energy)
    diag = {**diag, "method": "svd_global"}
    return DenoiseResult(denoised=out.astype(np.float32), diagnostics=diag)


def _patch_pod(x: np.ndarray, **kwargs) -> DenoiseResult:
    from ...denoise_kernels import patch_pod

    out, diag = patch_pod(
        x,
        patch_size=int(kwargs.get("patch_size", 8)),
        stride=int(kwargs.get("stride", 4)),
        rank=kwargs.get("rank"),
        energy=kwargs.get("energy"),
    )
    diag = {**diag, "method": "patch_pod"}
    return DenoiseResult(denoised=out.astype(np.float32), diagnostics=diag)


def _hankel_scanline_svd(x: np.ndarray, **kwargs) -> DenoiseResult:
    from ...denoise_kernels import hankel_scanline_svd

    out, diag = hankel_scanline_svd(
        x,
        window=int(kwargs.get("window", 40)),
        rank=kwargs.get("rank"),
        energy=kwargs.get("energy"),
        blend=float(kwargs.get("blend", 0.5)),
    )
    diag = {**diag, "method": "hankel_scanline_svd"}
    return DenoiseResult(denoised=out.astype(np.float32), diagnostics=diag)


def _nonlocal_lowrank_svd(x: np.ndarray, **kwargs) -> DenoiseResult:
    from ...denoise_kernels import nonlocal_lowrank_svd

    out, diag = nonlocal_lowrank_svd(
        x,
        patch_size=int(kwargs.get("patch_size", 8)),
        stride=int(kwargs.get("stride", 16)),
        group_size=int(kwargs.get("group_size", 16)),
        search_radius=int(kwargs.get("search_radius", 3)),
        rank=int(kwargs.get("rank", 4)),
    )
    diag = {**diag, "method": "nonlocal_lowrank_svd"}
    return DenoiseResult(denoised=out.astype(np.float32), diagnostics=diag)


_METHODS: dict[str, Callable[..., DenoiseResult]] = {
    "identity": _identity,
    "svd_global": _svd_global,
    "patch_pod": _patch_pod,
    "hankel_scanline_svd": _hankel_scanline_svd,
    "nonlocal_lowrank_svd": _nonlocal_lowrank_svd,
}


def get_method(method_id: str) -> Callable[..., DenoiseResult]:
    try:
        return _METHODS[str(method_id)]
    except KeyError:
        raise KeyError(f"Unknown method_id={method_id}. Available: {sorted(_METHODS)}")
