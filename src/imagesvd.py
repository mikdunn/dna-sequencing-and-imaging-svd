"""
Image SVD demo inspired by MATLAB's imagesvd.m.

- Loads a sample image (or path provided), computes SVD-based rank-r approximation.
- Saves reconstructed image to ../outputs.

Usage:
    python -m src.imagesvd --image fern.png --rank 50
    python -m src.imagesvd --rank 50  # uses a sample image
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, io, img_as_float
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path: str | None) -> np.ndarray:
    if path is None:
        img = img_as_float(data.astronaut())
    else:
        img = img_as_float(io.imread(path))
    return img


def svd_image(img: np.ndarray, rank: int) -> np.ndarray:
    m, n, p = img.shape if img.ndim == 3 else (*img.shape, 1)
    if p == 1:
        X = img
    else:
        # Reshape (m, n, p) -> (m, n*p) to match MATLAB approach
        X = img.reshape(m, n * p)
    # Compute SVD of X^T for consistency with MATLAB code
    # MATLAB used [V, S, U] = svd(X', 0)
    U, s, Vt = np.linalg.svd(X.T, full_matrices=False)
    # Rank-r approximation
    r = int(rank)
    U_r = U[:, :r]
    S_r = np.diag(s[:r])
    V_r = Vt[:r, :].T
    Xr = (U_r @ S_r @ V_r).T  # back to shape (m, n*p)
    if p == 1:
        out = Xr
    else:
        out = Xr.reshape(m, n, p)
    # Clip to [0,1]
    out = np.clip(out, 0, 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="Path to image file (png/jpg). If omitted, uses sample.")
    parser.add_argument("--rank", type=int, default=50, help="Rank for approximation")
    args = parser.parse_args()

    img = load_image(args.image)
    out = svd_image(img, args.rank)

    # Save
    base = os.path.basename(args.image) if args.image else "sample_astronaut"
    fname = OUT_DIR / f"imagesvd_rank_{args.rank}_{os.path.splitext(base)[0]}.png"
    plt.imsave(fname, out)
    print(f"Saved: {fname}")


if __name__ == "__main__":
    main()
