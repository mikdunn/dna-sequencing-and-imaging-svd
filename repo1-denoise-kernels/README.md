# Repo 1 — Denoising Kernels (CPU-first)

This subproject is the **kernel library**: small, composable denoisers you can call from scripts or benchmark harnesses.

## Included kernels (M1)

- Global SVD low-rank approximation (`svd_image`)
- Patch-stack POD/PCA denoising (`patch_pod`)
- Hankel-SVD over scanlines (`hankel_scanline_svd`)
- Simple nonlocal low-rank patch grouping (`nonlocal_lowrank_svd`)

## Install (editable)

From the monorepo root:

```bash
pip install -e repo1-denoise-kernels
```

## Quick use

```python
import numpy as np
from denoise_kernels import patch_pod

x = np.random.rand(128, 128).astype(np.float32)
y, diag = patch_pod(x, patch_size=8, stride=4, energy=0.95)
```
