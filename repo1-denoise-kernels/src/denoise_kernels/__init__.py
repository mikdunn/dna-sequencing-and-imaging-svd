from .svd import svd_image
from .classical import (
    global_svd,
    patch_pod,
    hankel_scanline_svd,
    nonlocal_lowrank_svd,
)

__all__ = [
    "svd_image",
    "global_svd",
    "patch_pod",
    "hankel_scanline_svd",
    "nonlocal_lowrank_svd",
]
